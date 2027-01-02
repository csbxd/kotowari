"""Failure tests for the offline report. No models or GPUs required."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .delta_result import DIRECT_BYTES, gpu


def records():
    rows = [
        dict(memory=stage, rank=rank, allocated=size)
        for stage in ("before", "first_forward", "warm", "roundtrips", "end")
        for rank, size in enumerate(DIRECT_BYTES)
    ]
    for tag in ("official_first", "coder_first", "coder_after_roundtrips", "official_after_roundtrips"):
        rows.append(dict(audit=tag, text_tensors=627, vision_tensors=809,
                         text_words=27_854_780_928, vision_words=1_921_845_760, different=0))
    for n in range(3):
        for dest in ("official", "coder393"):
            rows.append(dict(pair=n, to=dest, ms=10 + n))
    rows.append(dict(pair=-1, to="official", ms=25))
    return rows


class DeltaReports(unittest.TestCase):
    def verify(self, rows):
        with TemporaryDirectory() as root:
            path = Path(root) / "report"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return gpu(path)

    def test_timers_exclude_audits_and_warmup(self):
        self.assertEqual(self.verify(records())["warm"]["coder393"]["median_ms"], 11.5)

    def test_no_implicit_growth(self):
        for only_final in (True, False):
            rows = records()
            for row in rows:
                if row.get("rank") == 1 and (not only_final or row["memory"] == "end"):
                    row["allocated"] += 1
            with self.assertRaises(ValueError):
                self.verify(rows)

    def test_incomplete_or_wrong_target(self):
        for field, bad in (("different", 1), ("vision_tensors", 808), ("text_words", 1)):
            rows = records()
            next(row for row in rows if "audit" in row)[field] = bad
            with self.assertRaises(ValueError):
                self.verify(rows)
        with self.assertRaises(ValueError):
            self.verify(records()[:-1])
