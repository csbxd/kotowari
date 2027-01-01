"""CPU-only checks of synthetic projection schedules and rejection rules."""

import unittest
from types import SimpleNamespace

from checks import linear_schedule
from checks.compare_traces import sha
from checks.native_text_coverage import LinearEvidence, calibrated_methods, paired_controls


def report(tokens=257):
    data = dict(
        device="cuda:0",
        torch="test",
        cublas=1,
        native_workspace_bytes=4096,
        dynamic_libraries={
            "libcublas.so.13": {"sha256": "12" * 32},
            "libcublasLt.so.13": {"sha256": "34" * 32},
        },
        tokens=tokens,
    )
    rows = []
    for nk in linear_schedule.PROJECTIONS:
        options = linear_schedule.candidates(nk)
        method = "full" if nk == (256, 6656) else options[-1]
        row = dict(shape=[tokens, *nk], method=method)
        for label in ("pilot", "holdout"):
            native = sha(f"{label} {nk}".encode())
            attempts = []
            for name in options if label == "pilot" else [method]:
                digest = native if name == method else sha(name.encode())
                attempts.append(dict(method=name, sha256=digest))
                if name == method:
                    break
            row[label] = dict(native=native, bf16=native, attempts=attempts)
        rows.append(row)
    data["fp32_calibration"] = dict(
        version=2,
        seeds=[42, 393],
        projections=rows,
        environment=linear_schedule.environment(data),
    )
    return data


class ScheduleTest(unittest.TestCase):
    def test_candidates_and_head(self):
        self.assertEqual(linear_schedule.TILES, {(4096, 6656): (64, 4096), (6656, 19968): (128, 5120)})
        expected = {
            (4096, 6656): "tiled",
            (256, 6656): "full",
            (6656, 4096): "wmma_k16",
            (19968, 6656): "wmma_k16",
            (6656, 19968): "tiled",
            (202048, 6656): "full",
        }
        for t in (193, 257, 275, 2305):
            self.assertEqual(calibrated_methods(report(t)), expected)
        with self.assertRaises(ValueError):
            linear_schedule.candidates((202048, 6656))
        with self.assertRaisesRegex(ValueError, "Wrong FP32 control method"):
            paired_controls("down", dict(fp32_control_method="full"), [257, 6656], 19968, expected)
        with self.assertRaisesRegex(ValueError, "Wrong control tile"):
            row = dict(fp32_control_method="tiled", fp32_control_tile=[128, 4096])
            paired_controls("down", row, [257, 6656], 19968, expected)

    def test_fail_closed(self):
        for mutate in (
            lambda data, rows: data.update(native_workspace_bytes=0),
            lambda data, rows: data["dynamic_libraries"]["libcublas.so.13"].update(sha256="99" * 32),
            lambda data, rows: data["fp32_calibration"].update(seeds=[393, 42]),
            lambda data, rows: rows.pop(),
            lambda data, rows: rows.reverse(),
            lambda data, rows: rows[2].update(method="tiled"),
            lambda data, rows: rows[0]["pilot"]["attempts"].pop(1),
            lambda data, rows: rows[0]["pilot"]["attempts"].reverse(),
            lambda data, rows: rows[0]["pilot"]["attempts"][0].update(sha256=rows[0]["pilot"]["native"]),
            lambda data, rows: rows[0]["holdout"]["attempts"].extend(rows[0]["pilot"]["attempts"]),
            lambda data, rows: rows[0]["holdout"]["attempts"][0].update(sha256="ff" * 32),
            lambda data, rows: rows[0]["holdout"]["attempts"][0].update(method="wmma_k16"),
            lambda data, rows: rows[1].update(holdout=rows[1]["pilot"]),
            lambda data, rows: rows[1]["pilot"].update(bf16="ff" * 32),
        ):
            data = report()
            mutate(data, data["fp32_calibration"]["projections"])
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                calibrated_methods(data)

    def test_require_calibrated(self):
        args = SimpleNamespace(blas_dir=None, cuda=None, require_paired=False, require_calibrated=True)
        data = dict(observations={"x": {}}, native_hashes=0)
        with self.assertRaisesRegex(ValueError, "Missing FP32 calibration"):
            LinearEvidence(data, {}, {"observations": {"x": {}}}, args)


if __name__ == "__main__":
    unittest.main()
