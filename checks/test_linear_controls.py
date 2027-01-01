"""CPU-only checks for the declared and archived FP32 control schedules."""

import unittest
from types import SimpleNamespace

from checks.native_text_coverage import LinearEvidence, paired_controls


class LinearControlsTest(unittest.TestCase):
    def witness(self, k):
        return dict(
            sha256_native_bytes="ab" * 32,
            sha256_full_bf16="ab" * 32,
            sha256_full_fp32_rounded="01" * 32,
            sha256_control_fp32_rounded="ab" * 32,
            sha256_merged_bytes="34" * 32,
            full_gemm_native_different=0,
            full_bf16_native_different=0,
            full_fp32_native_different=3,
            control_fp32_native_different=0,
            extra_control_products=k,
            fp32_control_tile=None,
            fp32_control_method="wmma_k16",
            sha256_wmma_fp32="45" * 32,
            different=2,
            rank_elements=[193 * 6656] * 2,
            rank_bf16_native_different=[0, 0],
            rank_bf16_vs_rounded_accumulator=[2, 3],
            rank_bf16_sha256=["12" * 32, "23" * 32],
            native_bits="3f80",
            full_bf16="3f80",
            control_fp32="3f804000",
            full_fp32="3f818000",
        )

    def test_wmma_is_shape_bound(self):
        for width in (4096, 19968):
            row = self.witness(width)
            paired_controls("projection", row, [193, 6656], width)
            for mutation in (
                dict(fp32_control_method="full"),
                dict(fp32_control_method="tiled"),
                dict(fp32_control_tile=[64, 6656]),
                dict(sha256_wmma_fp32="bad"),
                dict(sha256_control_fp32_rounded="99" * 32),
                dict(control_fp32_native_different=1),
                dict(full_gemm_native_different=1),
                dict(extra_control_products=width - 1),
                dict(control_fp32="3f819999"),
            ):
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    paired_controls("projection", {**row, **mutation}, [193, 6656], width)
            with self.assertRaises(ValueError):
                paired_controls("wrong-shape", row, [194, 6656], width)
            row.pop("sha256_wmma_fp32")
            with self.assertRaises(ValueError):
                paired_controls("missing", row, [193, 6656], width)

    def test_archived_and_new_controls(self):
        row = self.witness(19968)
        row.pop("fp32_control_method")
        row.pop("sha256_wmma_fp32")
        row["fp32_control_tile"] = [128, 5120]
        paired_controls("legacy", row, [275, 6656], 19968)
        paired_controls("tiled", dict(row, fp32_control_method="tiled"), [275, 6656], 19968)
        row["fp32_control_tile"] = None
        with self.assertRaisesRegex(ValueError, "Untiled FP32 output"):
            paired_controls("legacy", row, [193, 6656], 19968)
        row.update(
            full_gemm_native_different=3,
            control_fp32_native_different=3,
            sha256_control_fp32_rounded=row["sha256_full_fp32_rounded"],
            control_fp32=row["full_fp32"],
        )
        paired_controls("legacy", row, [193, 6656], 19968)
        row["fp32_control_method"] = "full"
        paired_controls("full", row, [194, 6656], 19968)
        with self.assertRaisesRegex(ValueError, "Unexpected WMMA"):
            paired_controls("full", dict(row, sha256_wmma_fp32="00" * 32), [194, 6656], 19968)

    def test_no_partial_method_set(self):
        args = SimpleNamespace(blas_dir=None, cuda=None, require_paired=True)
        report = dict(observations={"wmma": self.witness(4096), "legacy": {}})
        with self.assertRaisesRegex(ValueError, "Incomplete FP32 control methods"):
            LinearEvidence(report, {}, {}, args)


if __name__ == "__main__":
    unittest.main()
