"""CPU checks for the attention witness. Set KOTOWARI_ATTENTION_GPU_TEST=1 for ATen CUDA."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks import reduce_attention as ra


def scalar_sum(values, threads, pack):
    """Direct lane assignment and XOR exchanges, independent of the tensor reshapes."""
    lanes = np.zeros(threads, np.float32)
    for i, value in enumerate(values):
        lanes[(i // pack) % threads] += value
    for distance in (16, 8, 4, 2, 1):
        lanes = lanes + lanes[np.arange(threads) ^ distance]
    leaders = lanes[::32]
    distance = len(leaders) // 2
    while distance:
        leaders = leaders + leaders[np.arange(len(leaders)) ^ distance]
        distance //= 2
    return leaders[0]


class ReductionTest(unittest.TestCase):
    def test_rounding_and_partial_turns(self):
        generator = np.random.default_rng(393)
        unequal = 0
        for n in (1, 3, 8, 15, 16, 17, 37, 51, 128, 255, 256, 257, 275, 2047, 2048, 2049, 2051, 4096):
            values = np.exp(generator.uniform(-12, 0, n).astype(np.float32))
            x = torch.from_numpy(values)
            expected_at = scalar_sum(values, 32 if n <= 2048 else 1024, 1)
            expected_alt = scalar_sum(values, 256, 8)
            self.assertEqual(ra.aten_sum(x).item(), expected_at)
            self.assertEqual(ra.denominator(x, 256, 8).item(), expected_alt)
            unequal += int(expected_at != expected_alt)
        self.assertGreater(unequal, 0)
        with self.assertRaises(ValueError):
            ra.denominator(x.bfloat16(), 256, 8)

    def test_swa_padding(self):
        self.assertEqual(list(ra.tiles(2304, True))[-1], (2048, 2304, 1, 2304))
        self.assertEqual(list(ra.tiles(2305, True))[-2], (2048, 2304, 1, 2305))
        self.assertEqual(list(ra.tiles(2305, True))[-1], (2304, 2305, 257, 2305))
        self.assertEqual(list(ra.tiles(2305, False))[-2], (2048, 2304, 0, 2304))

    def test_visibility(self):
        n = 2305
        rows = torch.arange(n)
        gap = rows[:, None] - rows
        for local in (False, True):
            visible = (gap >= 0) & (gap < (2048 if local else n))
            mask = torch.zeros((1, 1, n, n), dtype=ra.BF).masked_fill(~visible, torch.finfo(ra.BF).min)
            self.assertTrue(torch.equal(ra.checked_mask(mask, n, local), visible))
            # A stale key on a sliding row, or a future key on a full row.
            pos, key = (2050, 2) if local else (2049, 2050)
            mask[0, 0, pos, key] = 0
            with self.assertRaisesRegex(ValueError, "key sets"):
                ra.checked_mask(mask, n, local)

    def test_bf16_boundaries_and_head_mapping(self):
        # Exact FP32 partial sums. The first QK product is halfway between
        # BF16 numbers. The third output needs normalization BEFORE rounding.
        q = torch.zeros(17, 32, 128, dtype=ra.BF)
        q[:, :, :2] = 1
        k = torch.zeros(17, 2, 128, dtype=ra.BF)
        k[0, :, 0], k[0, :, 1] = 2.09375, -0.0078125
        k[1, :, 0], k[2:, :, 0] = 4, 2048
        v = torch.zeros_like(k)
        v[0, :, 0], v[1, :, 1] = 1, 1
        v[0, :, 2], v[1, :, 2] = 12, -11
        v[:, 1] *= -1
        dot = ra.rank_dot(q, k)
        self.assertTrue((dot[:, :, 0] == 2.09375).all())
        scaled = (dot * 128**-0.5).float()
        scaled[:, :, 2:] = -torch.inf
        exp = torch.exp(scaled - scaled.amax(-1, keepdim=True))
        probs = (exp / ra.denominator(exp, 256, 8)).to(ra.BF)
        context = ra.rank_value(probs, v)
        expected = torch.tensor([0x3EEB, 0x3F0B, 0xBEEE], dtype=torch.uint16).view(ra.BF)
        self.assertTrue((context[:, :16, :3] == expected).all())
        self.assertTrue((context[:, 16:, :3] == -expected).all())

    def narrow_case(self, device):
        n = 8
        q = torch.zeros(n, 32, 128, dtype=ra.BF, device=device)
        q[:, :, :2] = 1
        k = torch.zeros(n, 2, 128, dtype=ra.BF, device=device)
        k[0, :, 0], k[0, :, 1] = 2.09375, -0.0078125
        k[1, :, 0] = 4
        v = torch.zeros_like(k)
        v[0, :, 0], v[1, :, 1] = 1, 1
        v[0, :, 2], v[1, :, 2] = 12, -11
        # A future key always dominates if included. From row 2 onward,
        # all older exponentials underflow to zero, so each output is V_i.
        for i in range(2, n):
            k[i, :, 0] = i * 2048
            v[i, :, :] = i
        v[:, 1] *= -1
        padded = ra.narrow_kv(k).view(n, 2, 16, 128)
        for j, tile in enumerate(padded):
            self.assertTrue(torch.equal(tile[:, : j + 1], k[: j + 1].transpose(0, 1)))
            self.assertFalse(tile[:, j + 1 :].view(torch.int16).any())
        dot = ra.narrow_dot(q, k)
        self.assertTrue((dot[:, :, 0] == 2.09375).all())
        future = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)
        scaled = (dot * 128**-0.5).float().masked_fill(future, -torch.inf)
        exp = torch.exp(scaled - scaled.amax(-1, keepdim=True))
        probs = (exp / ra.denominator(exp, 256, 8)).to(ra.BF)
        context = ra.narrow_value(probs, v)
        expected = v.clone()
        expected[1, 0, :3] = torch.tensor([0x3EEB, 0x3F0B, 0xBEEE], device=device, dtype=torch.uint16).view(
            ra.BF
        )
        expected[1, 1] = -expected[1, 0]
        # The partial is merged into positive FP32 zero, including for -0.
        expected = (expected + 0.0).repeat_interleave(16, dim=1)
        self.assertFalse(ra.mismatch(context, expected).any())
        probs[0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "future"):
            ra.narrow_value(probs, v)

    def test_narrow_layout(self):
        # CPU lacks bmm(out_dtype=...). Only this directed probe has exactly
        # representable products and sums, so it can use this test double.
        def exact_product(lhs, rhs, *, out_dtype):
            self.assertEqual((lhs.dtype, rhs.dtype, out_dtype), (ra.BF, ra.BF, torch.float32))
            return lhs.float() @ rhs.float()

        with patch.object(torch, "bmm", exact_product):
            self.narrow_case(torch.device("cpu"))
        with self.assertRaises(ValueError):
            ra.narrow_kv(torch.zeros(17, 2, 128, dtype=ra.BF))

    def test_effects_cancellations_and_digest(self):
        def row(*x):
            return torch.tensor(x, dtype=ra.BF).view(1, 1, -1)

        native = row(0, 0, 0, 0, 0, 0, 0)
        qk = row(1, 0, 0, 1, 1, 0, 0)
        summed = row(1, 1, 0, 2, 0, 0, 0)
        pv = row(1, 1, 1, 3, 0, -0.0, 1)
        target = row(1, 1, 1, 3, 0, 0, 2)
        result = ra.compare((native, qk, summed, pv), target)
        self.assertFalse(result["exact"])
        self.assertEqual(result["different"], 5)
        self.assertEqual(result["unexplained"], 2)
        self.assertEqual(result["first_unexplained"]["candidate"], "8000")
        self.assertEqual(result["cancelled"], 1)
        self.assertEqual(result["attributed"], {"qk": 1, "sum": 1, "pv": 1, "qk+sum+pv": 1})
        result.update(operation="full_attention", sha256_input_file="a")
        replay = {"observations": {"context": result.copy()}}
        self.assertEqual(ra.bind_replay(replay, "context", result), "native_digest")
        replay["observations"]["context"]["sha256_native_bytes"] = "wrong"
        with self.assertRaisesRegex(ValueError, "sha256_native_bytes"):
            ra.bind_replay(replay, "context", result)

    @unittest.skipUnless(
        os.getenv("KOTOWARI_ATTENTION_GPU_TEST") == "1", "requires native CUDA environment"
    )
    def test_native_fp32_and_masks(self):
        from checks import native_text as native

        torch.manual_seed(393)
        device = torch.device("cuda:0")
        model, _ = native.load_model(native.MODEL, device)
        cfg = model.model.language_model.config
        self.narrow_case(device)
        for n in (1, 3, 8, 15, 16, 17, 37, 51, 128, 255, 256, 257, 275, 1024, 2048, 2049, 2051, 4096):
            x = torch.randn((4, 15, n), device=device, dtype=ra.BF)
            valid = torch.rand((15, n), device=device) > 0.3
            valid[:, 0] = True
            mask = torch.zeros((15, n), device=device, dtype=ra.BF).masked_fill(
                ~valid, torch.finfo(ra.BF).min
            )
            ra.normalize(x, mask, valid, 128**-0.5)
        n = 2049
        for local, make in (
            (True, native.muse.create_sliding_window_causal_mask),
            (False, native.muse.create_causal_mask),
        ):
            mask = make(
                config=cfg,
                inputs_embeds=torch.empty((1, n, cfg.hidden_size), device=device, dtype=ra.BF),
                attention_mask=None,
                past_key_values=None,
                position_ids=torch.arange(n, device=device)[None],
            )
            visible = ra.checked_mask(mask, n, local)
            self.assertEqual(int(visible.sum()), n * (n + 1) // 2 - int(local))
            self.assertEqual(int(visible[-1].sum()), n - int(local))


if __name__ == "__main__":
    unittest.main()
