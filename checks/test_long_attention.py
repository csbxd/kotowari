"""CPU-only controls. CUDA checks require actual engine traces via checks.long_attention."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from checks import long_attention as la


def xor_reduce(values):
    """Literal warp exchange and a second exchange among the warp leaders."""
    values = np.asarray(values, dtype=np.float32)
    if len(values) > 32:
        values = np.asarray([xor_reduce(w) for w in np.split(values, len(values) // 32)])
    offset = len(values) // 2
    while offset:
        values = values + values[np.arange(len(values)) ^ offset]
        offset //= 2
    return values[0]


def independent_aten(terms, row):
    n = len(terms)
    idx = np.arange(n)
    if n <= 9216:
        owners = idx % 1024
    elif n % 4 == 0 and n < 12256:
        owners = idx // 4 % 1024
    else:
        shift = row * n % 4
        begin = (1024 - shift) % 1024
        stop = begin + ((n - begin) // 4096) * 4096
        owners = (idx + shift) % 1024
        owners[begin:stop] = np.arange(stop - begin) // 4 % 1024
    lanes = np.zeros(1024, dtype=np.float32)
    np.add.at(lanes, owners, terms)
    return xor_reduce(lanes)


def independent_engine(terms, prefill):
    parts = np.zeros(256, dtype=np.float32)
    for i in range(0, len(terms), 4096):
        x = terms[i : i + 4096]
        if prefill:
            x = np.pad(x, (0, len(x) % 2))
            pairs = x[::2] + x[1::2]
            lanes = np.zeros(4, dtype=np.float32)
            np.add.at(lanes, np.arange(len(pairs)) % 4, pairs)
        else:
            lanes = np.zeros(256, dtype=np.float32)
            np.add.at(lanes, np.arange(len(x)) // 8 % 256, x)
        parts[i // 4096] = xor_reduce(lanes)
    return xor_reduce(parts)


class ExactControl:
    """Only use on the directed one-hot probe with exact products and sums."""

    @staticmethod
    def product(lhs, rhs, end, split=0, parts=1):
        if not split:
            return lhs.float() @ rhs.float().T
        values = []
        for i in range(parts):
            keys = slice(i * split, min(end, (i + 1) * split))
            values.append(lhs[:, keys].float() @ rhs[keys].float())
        return torch.stack(values)


class ScratchControl:
    """Encode absolute token, stripe and head independently at flat byte offsets."""

    def __init__(self):
        self.scratch = torch.empty(320 << 20, dtype=torch.uint8)
        self.calls = []

    def forward(self, q, k, v, past, mode=None):
        t = len(q)
        self.calls.append((past, t, mode))
        if mode is None:
            mode, tile, _ = la.plan(past + t, t)
            if t > tile:
                return q
        n = past + t
        parts = la.ceildiv(n, 2048 if mode == "long_narrow" else 4096)
        indices = torch.arange(past * 16, n * 16, dtype=torch.float32)
        base = 0
        if mode != "prefill":
            ld = la.pad16(n)
            self.scratch.view(la.BF)[: 16 * t * ld].view(-1, ld)[:] = indices[:, None].remainder(256)
            base = 1 << 26
        fp32 = self.scratch.view(la.FP)
        for part in range(parts):
            head = base + part * t * 2048
            fp32[head : head + t * 2048 : 128] = indices + part
        base += parts * t * 2048
        fp32[base : base + 32 * t : 2] = indices
        fp32[base + 1 : base + 32 * t : 2] = -indices
        return q


class LongTest(unittest.TestCase):
    def test_schedule(self):
        for n, t, expected in [
            (12288, 4096, ("prefill", 512, 4096)),
            (69632, 4096, ("prefill", 512, 4096)),
            (262144, 4096, ("prefill", 512, 4096)),
            (262145, 4096, ("prefill", 128, 4096)),
            (1044480, 4096, ("prefill", 128, 4096)),
            (1048536, 88, ("prefill", 128, 4096)),
            (1048536, 8, ("long_narrow", 8, 2048)),
            (1048537, 1, ("long_narrow", 8, 2048)),
            (1048576, 17, ("long_wide", 8, 4096)),
        ]:
            self.assertEqual(la.plan(n, t), expected)
            rows = la.select(t, expected[1], None)
            self.assertEqual((rows[0], rows[-1]), (0, t - 1))
            if t > expected[1]:
                self.assertIn(expected[1], rows)
                self.assertIn(expected[1] - 1, rows)
        for n, t in [(8192, 256), (65536, 1), (1048577, 1), (8500, 255)]:
            with self.assertRaises(ValueError):
                la.plan(n, t)
        with self.assertRaises(ValueError):
            la.select(8, 8, [1, 1])

    def test_scratch_and_capture(self):
        for past, t, rows in ((8192, 513, [0, 511, 512]), (65536, 3, [0, 2])):
            bridge = ScratchControl()
            q = torch.zeros(t, 16, 128, dtype=la.BF)
            _, saved = la.observe(bridge, q, None, None, past + t, rows, q)
            self.assertEqual(bridge.calls[0], (past, t, None))
            if past == 8192:
                self.assertEqual(bridge.calls[1:], [(8192, 512, "prefill"), (8704, 1, "prefill")])
            self.assertEqual(sorted(saved), rows)
            for j, (stats, part, logits) in saved.items():
                idx = (past + j) * 16 + 15
                self.assertEqual(stats[15, 0].item(), idx)
                self.assertEqual(stats[15, 1].item(), -idx)
                self.assertEqual(part[-1, 15, 0].item(), idx + len(part) - 1)
                if past == 65536:
                    self.assertEqual(logits[15, -1].item(), idx % 256)
                else:
                    self.assertIsNone(logits)
            bad = q.clone()
            bad[1, 15, 127] = -0.0  # Unselected row must still match the original context.
            with self.assertRaisesRegex(ValueError, "Captured vs production"):
                la.observe(bridge, q, None, None, past + t, rows, bad)

    def test_long_sums(self):
        rng = np.random.default_rng(393)
        different = 0
        for n in (8448, 9216, 9217, 10240, 12256, 12288, 65537, 69632, 1048536, 1048537, 1048576):
            values = np.exp(rng.uniform(-15, 0, (4, n)).astype(np.float32))
            values[1, n // 2 :] = 0
            values[2, -5:] = 0
            x = torch.from_numpy(values)
            np.testing.assert_array_equal(
                la.aten_sum(x).flatten().numpy(), [independent_aten(xs, i) for i, xs in enumerate(values)]
            )
            for prefill in (False, True):
                expected = np.array([independent_engine(xs, prefill) for xs in values])
                np.testing.assert_array_equal(la.alternate_sum(x, prefill).flatten().numpy(), expected)
            different += int((la.alternate_sum(x, False) != la.alternate_sum(x, True)).sum())
        self.assertGreater(different, 0)

        # Synthetic FP32 numerators straddling the BF16 midpoint for p[0].
        # In the first row the small terms vanish in one prefill lane.
        # In the second row they vanish in one ATen lane across 256 stripes.
        for n, start, step, tiny, prefill, expected in (
            (12288, 8, 8, 2**-26, True, ["3f7f", "3f80"]),
            (1048576, 4096, 4096, 2**-25, False, ["3f80", "3f7f"]),
        ):
            terms = torch.zeros(1, n)
            terms[0, 0], terms[0, 1] = 1.0, 2**-9
            terms[0, start : (4096 if prefill else n) : step] = tiny
            sums = la.aten_sum(terms), la.alternate_sum(terms, prefill)
            self.assertEqual([la.bits((terms[0, 0] / s[0, 0]).to(la.BF)) for s in sums], expected)

    def test_fp32_pv_merge(self):
        parts = torch.tensor([16777216, 1, -16777216, 7], dtype=la.FP)[:, None]
        self.assertEqual(la.merge_parts(parts, 3).item(), 0)
        self.assertEqual(la.merge_parts(parts, 4).item(), 7)
        with self.assertRaisesRegex(ValueError, "0000 vs 8000"):
            la.check_equal(torch.tensor([0.0], dtype=la.BF), torch.tensor([-0.0], dtype=la.BF), "Zero")

    def test_merged(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            ids = np.arange(3, dtype="<i4")
            m = {
                "input_ids": ids.tolist(),
                "tokens": 3,
                "sp": 0,
                "sha256_prompt": la.sha(ids),
                "shapes": {},
                "sha256_tensors": {},
                "derived": {},
            }
            for field, heads in (("q", 32), ("k", 2), ("v", 2)):
                filename = f"layer.03.{field}.bf16"
                raw = np.arange(3 * heads * 128, dtype="<u2").reshape(3, heads, 128)
                raw.tofile(root / filename)
                m["shapes"][filename] = list(raw.shape)
                m["sha256_tensors"][filename] = la.sha(raw)
            (root / "manifest.json").write_text(json.dumps(m))
            info, ranks = la.read_inputs(root, 3, 12288, 4096)
            self.assertTrue(info["synthetic"])
            self.assertFalse(info["compare_captured_context"])
            self.assertEqual(ranks[0]["q"][0, 0, 0].view(torch.int16), (8192 % 3) * 4096)
            self.assertEqual(ranks[1]["v"][-1, 0].view(torch.int16), (12287 % 3) * 256 + 128)
            with (root / "layer.03.k.bf16").open("r+b") as f:
                f.write(b"\x11\x22")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                la.read_inputs(root, 3, 12288, 4096)

    def test_capture_and_regroup(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            n, t = 65536 + 88, 88
            np.arange(n, dtype="<i4").tofile(root / "prompt.bin")
            for r in range(2):
                (root / f"rank{r}").mkdir()
                shapes = {}
                for field in ("q", "k", "v", "context"):
                    filename = f"rank{r}/layer.03.{field}.bf16"
                    shape = [n, 1, 128] if field in ("k", "v") else [t, 16, 128]
                    shapes[filename] = shape
                    with (root / filename).open("wb") as f:
                        f.truncate(2 * int(np.prod(shape)))
                        if field == "q":
                            f.seek((t - 8) * 4096)
                            f.write(b"\x00\x80")
                (root / f"rank{r}/shapes.json").write_text(json.dumps(shapes))
            full, ranks = la.read_inputs(root, 3)
            self.assertEqual(full["t"], 88)
            self.assertTrue(full["compare_captured_context"])
            self.assertIn("context", ranks[1])
            short, ranks = la.read_inputs(root, 3, t=8)
            self.assertFalse(short["synthetic"])
            self.assertTrue(short["regrouped"])
            self.assertNotIn("context", ranks[0])
            self.assertEqual(la.bits(ranks[1]["q"][0, 0, 0]), "8000")
            self.assertEqual(short["sha256_files"], full["sha256_files"])
            with (root / "rank0/layer.03.v.bf16").open("r+b") as f:
                f.write(b"\x80\x7f")
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                la.read_inputs(root, 3, t=8)

    def test_official_directed(self):
        # One exact winning key. Mask a larger forbidden future score. Every
        # exponent is exactly 0 or 1, allowing a CPU softmax control.
        from transformers import masking_utils

        from checks.native_text import MODELING_SHA256, muse

        self.assertEqual(la.sha(Path(masking_utils.__file__).read_bytes()), la.MASKING_SHA)

        self.assertEqual(la.sha(Path(muse.__file__).read_bytes()), MODELING_SHA256)
        module = SimpleNamespace(training=False, scaling=128**-0.5, num_key_value_groups=16)
        for n, end, groups, mode in ((12288, 8193, 2, "prefill"), (65539, 65537, 1, "long_narrow")):
            ld = la.pad16(n)
            split = 4096 if mode == "prefill" else 2048
            q = torch.zeros((groups, 16, 128), dtype=la.BF)
            k = torch.zeros((groups, ld, 128), dtype=la.BF)
            v = torch.zeros_like(k)
            q[:, :, 0] = 1
            k[:, :, 0] = -2048
            k[:, 0, 0] = 2048
            k[:, end:, 0] = 4096
            v[:, 0] = torch.arange(128, dtype=la.BF)
            v[-1, 0] *= 2
            v[:, end:] = -1
            expected = v[:, :1].repeat(1, 16, 1).reshape(1, groups * 16, 128)
            saved = []
            for r in range(groups):
                stats = torch.tensor([181.0, 1.0]).repeat(16, 1)
                partials = torch.zeros((la.ceildiv(n, split), 16, 128))
                partials[0] = v[r, 0]
                logits = None
                if mode != "prefill":
                    logits = q.new_full((16, ld), -181)
                    logits[:, 0] = 181
                    logits[:, end:] = -torch.inf
                saved.append((stats, partials, logits))

            operands = (ExactControl, module, q, k, v, n, end - 1, mode, split, expected, saved)
            row = la.row_witness(*operands)
            self.assertEqual(row["elements"], groups * 2048)
            self.assertEqual(row["visible_pairs"], groups * 16 * end)
            self.assertEqual(row["unexplained"], 0)
            self.assertEqual(row["different"], 0)
            saved[0][1][-1, 0, 0] = -0.0
            with self.assertRaisesRegex(ValueError, "PV partials"):
                la.row_witness(*operands)


if __name__ == "__main__":
    unittest.main()
