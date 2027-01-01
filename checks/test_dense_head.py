"""CPU checks of full-row coverage, the actual Transformers head and failure paths."""

import itertools
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from . import dense_head as head


class DenseHeadTest(unittest.TestCase):
    def test_exact_tail_and_every_preceding_position(self):
        for n in range(129, 4097):
            for tail in (1, 4, 16, 17, 128):
                cuts = list(head.sections(n, tail))
                self.assertEqual(cuts[0][0], 0)
                self.assertEqual(cuts[-1], (n - tail, n))
                self.assertTrue(all(1 <= b - a <= 128 for a, b in cuts))
                self.assertTrue(all(x[1] == y[0] for x, y in itertools.pairwise(cuts)))
        for args in [(128, 4), (4097, 4), (193, 0), (193, 129)]:
            with self.assertRaises(ValueError):
                list(head.sections(*args))

    def test_absolute_weight_offsets_and_type(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            shape = (head.H,)
            save_file({"norm": torch.zeros(shape, dtype=head.BF16)}, path)
            offset = path.stat().st_size - 2 * head.H
            line = f"{path} {offset} 1 {head.H}"
            head.weight_span(line, path, "norm", shape)
            for wrong in [line.replace(f" {offset} ", f" {offset + 2} "), line.replace(" 1 ", " 2 ")]:
                with self.assertRaises(ValueError):
                    head.weight_span(wrong, path, "norm", shape)
            save_file({"norm": torch.zeros(shape)}, path)
            with self.assertRaises(ValueError):
                head.weight_span(line, path, "norm", shape)

    def test_choose_wheel_before_running(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = SimpleNamespace(version=head.blas.BLAS_VERSION, locate_file=lambda _: root)
            with (
                patch.object(head, "distribution", return_value=dist),
                patch.dict(os.environ, LD_LIBRARY_PATH="other"),
                patch.object(head.os, "execv") as restart,
            ):
                with (
                    patch.object(head, "digest", side_effect=["abc", "abc", "xyz", "ABC"]),
                    self.assertRaises(ValueError),
                ):
                    head.select_blas()
                restart.assert_not_called()
                with patch.object(head, "digest", return_value="abc"):
                    head.select_blas()
                    head.select_blas()
                restart.assert_called_once()
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], f"{root.resolve()}:other")

    def test_signed_zero_and_last_label(self):
        x = torch.zeros((2, 4), dtype=head.BF16)
        y = x.clone()
        y[0, -1] = -0.0
        with self.assertRaises(ValueError):
            head.expect(x, y, "signed zero")
        rows = head.diagnostics(3, torch.tensor([1]), x, x, y, x, (x, y), (x, x))
        self.assertEqual(rows[0]["position"], 3)
        self.assertEqual(rows[0]["logit_bits"], 1)
        self.assertFalse(rows[0]["top_changed"])
        self.assertEqual(rows[0]["native_ties"], 4)
        self.assertAlmostEqual(rows[0]["nll_native"], math.log(4))
        self.assertIsNone(rows[1]["nll_engine"])

    @torch.inference_mode()
    def test_full_replay_checks_unselected_scores_before_the_tail(self):
        # Use the real pinned outer forward with two small synthetic parameters.
        # One row differs upstream. Both same-operand replays must still succeed.
        self.addCleanup(setattr, torch.backends.mkldnn, "enabled", torch.backends.mkldnn.enabled)
        torch.backends.mkldnn.enabled = False
        n, h, vocab, tail = 193, 128, 32, 4
        config = head.native.MuseGlimmerConfig(
            text_config={
                "hidden_size": h,
                "head_dim": h,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "vocab_size": vocab,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 0,
            }
        )
        with torch.device("meta"):
            model = head.muse.MuseGlimmerForConditionalGeneration(config).eval()
        norm = model.model.language_model.norm
        norm.weight = torch.nn.Parameter(torch.ones(h, dtype=head.BF16))
        weight = torch.zeros((vocab, h), dtype=head.BF16)
        weight[:, 0] = torch.arange(vocab) / vocab
        model.lm_head.weight = torch.nn.Parameter(weight)
        cpu = torch.device("cpu")

        def control(x, w, *, bf16_out=False, **_):
            y = torch.nn.functional.linear(x[None], w)[0]
            return y if bf16_out else y.float()

        with patch.multiple(head, DEVICE=cpu, RANKS=(cpu, cpu), H=h, VOCAB=vocab):
            x = torch.ones((n, h), dtype=head.BF16)
            final = norm(x[None])[0]
            raw, scores = head.project(model, final)
            text = config.text_config
            expected = torch.tanh(raw * text.output_multiplier / text.final_logit_softcapping)
            head.expect(expected * text.final_logit_softcapping, scores, "official softcap")
            worker = {
                head.STATE: x,
                "final": final[-tail:],
                "raw_logits": raw[-tail:],
                "logits": scores[-tail:],
            }
            native = {k: v.clone() for k, v in worker.items()}
            native[head.STATE][0, 0] = -1
            case = head.Capture([1] * n, native, worker, raw[-tail:].float(), {"anchor": 0})

            class FakeRank:
                change = None

                def last(self, rank, state, start, end):
                    cols = slice(rank * 16, (rank + 1) * 16)
                    values = (
                        final[start:end].clone(),
                        raw[start:end, cols].float(),
                        scores[start:end, cols].float(),
                    )
                    if self.change is not None and not start and rank == 1:
                        part = head.bits(values[self.change])
                        part[0, 0] ^= 1 if self.change != 2 else 1 << 16
                    return values

            ranks = FakeRank()
            result = head.compare(case, model, ranks, control)
            self.assertEqual(result["tile_rows"], [128, 61, 4])
            self.assertEqual(result["logits"], n * vocab)
            self.assertEqual(result["changed_positions"], 1)
            self.assertEqual(result["labels"], n - 1)
            self.assertEqual(result["equal_operand_replay"]["unexplained"], 0)
            for i, failure in enumerate(("RMS reduction", "FP32 accumulator", "pointwise softcap")):
                ranks.change = i
                with self.assertRaisesRegex(ValueError, failure):
                    head.compare(case, model, ranks, control)
            ranks.change = None
            head.bits(case.accumulators)[-1, -1] ^= 1
            with self.assertRaisesRegex(ValueError, "Worker FP32 tail"):
                head.compare(case, model, ranks, control)
