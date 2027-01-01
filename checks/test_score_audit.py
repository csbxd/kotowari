"""CPU-only score guards. Synthetic metadata never stands in for a device run."""

import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np

from checks import audit, metrics
from checks.compare_traces import VOCAB


def score_fixture():
    cases = []
    for name, prompt, width in (
        ("plain", 2045, 8),
        ("sp", 2045, 16),
        ("sp_zero", 2045, 8),
        ("plain_again", 2045, 16),
        ("stripe", 4093, 8),
        ("split", 8189, 16),
        ("long", 65533, 8),
        ("filters", 8, 8),
        ("million", 1048536, 8),
        ("retrieval", 1048536, 8),
    ):
        if name == "filters":
            blocks = [[1, 1], [8, 1], [8, 4]]
        elif name == "retrieval":
            blocks = [[1, 1], [8, 5]]
        elif name == "million":
            blocks = [[1, 1]] + [[8, 8]] * 4 + [[7, 7]]
        else:
            blocks = [[1, 1], [3, 3]] + [[width, width]] * (32 // width) + [[4, 4]]
        cases.append(
            dict(
                case=name,
                model="coder393-sp" if name in ("sp", "sp_zero") else "coder393",
                scale=int(name == "sp"),
                prompt=prompt,
                width=width,
                blocks=blocks,
                rows=sum(n for _, n in blocks),
                restarts=int(name == "filters"),
                eos=name in ("filters", "retrieval"),
                draft_cached=prompt,
                serial_cached=1040384 if name == "million" else 0,
                scores_sha256=("1" if name == "sp" else "0") * 64,
            )
        )
        if name == "million":
            cases[-1].update(cold_cached=0, cold_rows=40, cold_scores_sha256="0" * 64)
    return dict(test="step_scores", passed=True, vocab=VOCAB, cases=cases)


def slot_fixture():
    cases = [dict(case="cancelled", committed=4096), dict(case="vision_inputs", start=8, image_tokens=12)]

    def add(name, *, score="0", cached=0, tokens=8, **params):
        cases.append(
            dict(
                case=name,
                tokens=tokens,
                tokens_sha256="a" * 64 if tokens else None,
                scores_sha256=score * 64,
                timing=dict(cache_n=cached, prompt_n=5000 - cached),
                **params,
            )
        )

    for model in ("coder393", "coder393-sp"):
        for name in ("seed", "append", "edit", "repeat", "append_cold", "edit_cold"):
            cached = {"append": 4096, "edit": 4096, "repeat": 5000}.get(name, 0)
            add("turn_" + name, cached=cached, model=model)
    for name in ("plain", "salt", "key", "plain_again", "sp", "sp_zero", "sp_half"):
        for suffix in ("", "_repeat"):
            add(
                name + suffix,
                score={"sp": "1", "sp_half": "2"}.get(name, "0"),
                tokens=0,
                spec="off",
                cached=5000 if suffix else 0,
                model="coder393-sp" if name.startswith("sp") else "coder393",
                scale={"sp": 1, "sp_half": 0.5}.get(name, 0),
            )
    for name in ("greedy", "filters", "penalties", "unbounded_k", "single"):
        for spec in ("off", "dflash"):
            add(name, spec=spec)
    add("cancel_resume", cached=4096)
    add("png_repeat", cached=5000)
    add("png_reencoded", cached=5000)
    for name in (
        "cancel_cold",
        "png",
        "jpeg",
        "jpeg_repeat",
        "png_text_edit",
        "png_text_cold",
        "mixed",
        "mixed_cold",
    ):
        add(name)
    for name in ("frame_edit", "frame_cold", "frame_repeat", "png_swap", "png_swap_cold"):
        add(name, score="3")
    for name in ("small48", "still", "pack64", "pack64_cold"):
        add(name, tokens=0)
    return dict(test="slot_gpu", passed=True, vocab=VOCAB, cases=cases)


class ScoreAudit(unittest.TestCase):
    def test_every_record_is_required(self):
        for check, report in ((audit.slot, slot_fixture()), (audit.step_scores, score_fixture())):
            check(report)
            cases = report["cases"]
            for i, case in enumerate(cases):
                with self.subTest(name=case["case"], index=i), self.assertRaises(ValueError):
                    check(dict(report, cases=cases[:i] + cases[i + 1 :]))
            with self.assertRaises(ValueError):
                check(dict(report, cases=cases + [cases[0]]))

    def test_explicit_full_context(self):
        data = score_fixture()
        self.assertTrue(audit.step_scores(data, require_full=True)["full_context"])
        del data["cases"][-2:]
        self.assertFalse(audit.step_scores(data)["full_context"])
        with self.assertRaises(ValueError):
            audit.step_scores(data, require_full=True)

    def test_cold_fork_is_required_only_on_edited_million_prompt(self):
        for field, bad_values in (
            ("cold_cached", (1, False, 0.0)),
            ("cold_rows", (39, 41, 40.0)),
            ("cold_scores_sha256", ("f" * 64, "0" * 63, None)),
        ):
            data = score_fixture()
            fork, retrieval = data["cases"][-2:]
            value = fork.pop(field)
            with self.subTest(missing=field), self.assertRaises(ValueError):
                audit.step_scores(data)
            for bad in bad_values:
                fork[field] = bad
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    audit.step_scores(data, require_full=True)
            fork[field] = value
            retrieval[field] = value
            with self.subTest(unexpected=field), self.assertRaises(ValueError):
                audit.step_scores(data)

    def test_state_trace_requires_all_bytes_and_actual_restoration(self):
        scores = score_fixture()
        record = dict(
            test="state", passed=True, prompt=1048536, restored=[0, 1048536, 1040384, 1048536, 0],
            bytes=dict(global_kv=13958111232, swa_kv=82427904, draft_kv=41943040, logits=808192),
            bytes_per_state=14083290368, edited_prefix_bytes=13849591808,
            changed_controls=["global_kv", "logits"], equal_pairs=[[0, 1], [2, 3], [2, 4]],
        )
        self.assertEqual(audit.state(record, scores)["compared_bytes"], 42249871104)
        for k in record:
            with self.subTest(missing=k), self.assertRaises(ValueError):
                audit.state({a: b for a, b in record.items() if a != k}, scores)
        for k in record["bytes"]:
            sizes = record["bytes"].copy()
            sizes[k] -= 1
            with self.subTest(short=k), self.assertRaises(ValueError):
                audit.state({**record, "bytes": sizes}, scores)
        for replacement in (1, 0.0, False):
            altered = record["restored"].copy()
            altered[-1] = replacement
            with self.subTest(hit=replacement), self.assertRaises(ValueError):
                audit.state({**record, "restored": altered}, scores)
        scores["cases"][-2]["serial_cached"] -= 4096
        with self.assertRaises(ValueError):
            audit.state(record, scores)

    def test_boundary_after_sixteen(self):
        for name, cutoff in (("stripe", 19), ("million", 16)):
            for seen in (cutoff, cutoff + 1):
                data = score_fixture()
                case = next(c for c in data["cases"] if c["case"] == name)
                blocks = [[1, 1], [3, 3]] if name == "stripe" else [[1, 1]]
                blocks += [[8, 1]] * (seen - sum(n for _, n in blocks)) + [[8, 2]]
                blocks += [[min(8, 40 - pos), 1] for pos in range(seen + 2, 40)]
                case.update(blocks=blocks, restarts=sum(n < limit for limit, n in blocks[:-1]))
                with self.subTest(name=name, seen=seen):
                    if seen == cutoff:
                        with self.assertRaises(ValueError):
                            audit.step_scores(data)
                    else:
                        audit.step_scores(data)

    def test_duplicate_options(self):
        for module, args in (
            (audit, ["--slot", "a", "--slot", "b"]),
            (audit, ["--state", "a"]),
            (audit, ["--state", "a", "--state", "b", "--step-scores", "c"]),
            (audit, ["--step-scores", "a", "--step-scores", "b"]),
            (metrics, ["--native", "a", "--native", "b", "--merged", "c"]),
            (metrics, ["--native", "a", "--merged", "b", "--merged", "c"]),
        ):
            with self.subTest(args=args), patch.object(sys, "argv", ["test", *args]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    module.main()
                self.assertEqual(exc.exception.code, 2)

    def test_diagnostic_counts_both_unsampled_words(self):
        a = np.zeros((1, VOCAB), dtype="<f4")
        b = a.copy()
        b[0, -2:] = -0.0
        row = metrics.statistics("cpu", [0], a, b)
        self.assertTrue(row["diagnostic_only"])
        self.assertFalse(row["bit_equal"])
        self.assertEqual((row["different"], row["argmax_same"], row["max_abs"]), (2, 1, 0.0))
        with self.assertRaises(ValueError):
            metrics.statistics("cpu", [0], a, b[:, :-1])


if __name__ == "__main__":
    unittest.main()
