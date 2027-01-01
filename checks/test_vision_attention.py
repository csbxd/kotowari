"""CPU-only guards. No synthetic output is passed off as a device comparison."""

import copy
import tempfile
import unittest
from pathlib import Path

import torch

from . import vision_attention as attention


class TestVisionAttention(unittest.TestCase):
    def source(self, h, w):
        native = attention.native
        return dict(
            versions=native.VERSIONS,
            source_sha256="a" * 64,
            implementation_sha256=native.SOURCE_HASHES,
            checkpoint_sha256=native.CHECKPOINT_HASHES,
            replay_sha256=None,
            image_grid_thw=[[1, h, w]],
            image_tokens=h * w // 4,
            preprocess_only=False,
            device="cuda:0",
            attention="eager",
            shapes=native.layout(h, w),
        )

    def test_grids_and_capture_provenance(self):
        for h, w in [(2, 2), (32, 32), (90, 110), (128, 128)]:
            self.assertEqual(attention.manifest(self.source(h, w)), h * w)
        base = self.source(90, 110)
        for change in (
            dict(eager_head_batch=4),
            dict(head_batch_scope="full_attention"),
            dict(replay_sha256={}),
            dict(reduction_checks={}),
            dict(checkpoint_sha256={}),
            dict(implementation_sha256={}),
            dict(versions={}),
            dict(source_sha256="bad"),
            dict(image_grid_thw=[[2, 90, 110]]),
            dict(image_tokens=1),
            dict(preprocess_only=True),
            dict(device="cpu"),
            dict(attention="sdpa"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                attention.manifest(dict(base, **change))
        shortened = copy.deepcopy(base)
        del shortened["shapes"]["layer.49.attention.bf16"]
        with self.assertRaises(ValueError):
            attention.manifest(shortened)

    def test_strict_bits_and_layout(self):
        ref = torch.zeros((4, 1536), dtype=torch.int16)
        self.assertEqual(attention.compare(ref, ref)["different"], 0)
        actual = ref.clone()
        actual[3, 1535] = -32768
        record = attention.compare(actual, ref)
        self.assertEqual(record["different"], 1)
        self.assertEqual(record["first"], [3, 1535])
        self.assertEqual((record["actual_bits"], record["native_bits"]), (0x8000, 0))
        with self.assertRaises(ValueError):
            attention.compare(actual[:-1], ref)
        with self.assertRaises(ValueError):
            attention.compare(actual.float(), ref.float())

    def test_truncated_or_nonfinite_operand(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            field = folder / "layer.3.q.bf16"
            raw = bytearray(2 * 4 * 1536)
            field.write_bytes(raw)
            values, _ = attention.operand(folder, 3, "q", 4)
            self.assertEqual(tuple(values.shape), (4, 1536))
            for bad in [raw[:-1], raw + b"\0", raw[:-2] + b"\x80\x7f", raw[:-2] + b"\xc0\xff"]:
                field.write_bytes(bad)
                with self.assertRaises(ValueError):
                    attention.operand(folder, 3, "q", 4)
