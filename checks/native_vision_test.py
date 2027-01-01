"""CPU tests for checks.native_vision, with an optional tiny official HF graph."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from checks.native_vision import (
    ATTENTION_REPLAY,
    Trace,
    compare,
    compare_field,
    layout,
    load_model,
    process_image,
    reproduced_reduction,
    run_worker,
    trace_forward,
)


class NativeVisionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "ref"
        self.actual = self.root / "actual"
        self.local = self.root / "local"
        for directory in (self.ref, self.actual, self.local):
            directory.mkdir()

    def use_cpu_blas(self):
        # Tiny BF16 GEMMs may be unsupported by the host's oneDNN backend.
        import torch

        self.addCleanup(setattr, torch.backends.mkldnn, "enabled", torch.backends.mkldnn.enabled)
        torch.backends.mkldnn.enabled = False

    def test_grid_and_shapes(self):
        shapes = layout(12, 36)
        self.assertEqual(len(shapes), 463)
        self.assertEqual(shapes["patches.bf16"], [432, 1176])
        self.assertEqual(shapes["windows.i32"], [3])
        self.assertEqual(shapes["layer.49.gelu.bf16"], [432, 8960])
        self.assertEqual(shapes["shuffle.bf16"], [108, 6144])
        self.assertEqual(shapes["normalized.bf16"], [108, 6656])
        self.assertEqual(layout(128, 128)["windows.i32"], [17])
        for invalid in ((0, 2), (1, 2), (128, 130)):
            with self.assertRaises(ValueError):
                layout(*invalid)

    def test_bitwise_comparison_and_localization(self):
        shapes = {"a.bf16": [1, 2], "b.bf16": [1, 2]}
        for name in shapes:
            np.array([0, 0x3F80], "<u2").tofile(self.ref / name)
            np.array([0x8000, 0x3F80], "<u2").tofile(self.actual / name)
        np.array([0, 0x3F80], "<u2").tofile(self.local / "a.bf16")
        np.array([0x8000, 0x3F80], "<u2").tofile(self.local / "b.bf16")
        result = compare(self.ref, self.actual, shapes, self.local)
        self.assertFalse(result["strict_bit_exact"])
        self.assertEqual(result["first_divergence"], "a.bf16")
        self.assertEqual(result["fields"]["a.bf16"]["first_index"], [0, 0])
        self.assertEqual(result["fields"]["a.bf16"]["max_abs_finite"], 0)
        self.assertEqual(result["local_divergences"], ["a.bf16"])
        self.assertEqual(result["inherited_count"], 1)

    def test_nonfinite_short_and_missing(self):
        for root in (self.ref, self.actual):
            np.array([0x7F80], "<u2").tofile(root / "a.bf16")
        result = compare_field(self.ref, self.actual, "a.bf16", [1])
        self.assertFalse(result["exact"])
        self.assertEqual(result["nonfinite_pairs"], 1)
        self.assertIn("error", compare_field(self.ref, self.actual, "a.bf16", [2]))
        self.assertIn("error", compare_field(self.ref, self.actual, "missing.f32", [1]))

    def test_bias_epilogue_never_counts_as_a_reduction(self):
        old = {"exact": True, "different": 0, "method": "tiled_fp32_sum_bias_last"}
        self.assertFalse(reproduced_reduction("layer.0.output.bf16", old))
        packed = {"exact": True, "different": 0, "method": "perception_rms_packed"}
        self.assertTrue(reproduced_reduction("normalized.bf16", packed))
        self.assertFalse(reproduced_reduction("layer.0.output.bf16", packed))
        self.assertFalse(reproduced_reduction("normalized.bf16", {**packed, "different": 1}))

    def test_replay_verdict_checks_every_field(self):
        from checks.audit import vision

        exact = {"exact": True, "different": 0, "nonfinite_pairs": 0}
        changed = {"exact": False, "different": 1, "nonfinite_pairs": 0}
        fields = {k: dict(exact, same_operands=exact.copy()) for k in layout(2, 2)}
        key = "layer.3.attention.bf16"
        fields[key] = dict(changed, same_operands=changed)
        check = {"method": ATTENTION_REPLAY, "exact": True, "different": 0}
        report = {
            "fields": fields,
            "preprocess_only": False,
            "image_grid_thw": [[1, 2, 2]],
            "first_divergence": key,
            "strict_bit_exact": False,
            "status": "reproduced_by_reduction",
            "reduction_checks": {key: check},
            "local_divergences": [key],
            "unexplained_local": [],
        }
        self.assertEqual(vision(report)["reproduced"], 1)
        for old in (
            "query_tiles_and_softmax_tree",
            "native_softmax_and_full_or_tiled_pv",
            "q256_native_softmax_and_full_or_tiled_pv",
        ):
            with self.subTest(method=old), self.assertRaises(ValueError):
                vision({**report, "reduction_checks": {key: {**check, "method": old}}})
        for altered in [
            {"fields": {key: fields[key]}},
            {"local_divergences": []},
            {"unexplained_local": [key]},
            {"reduction_checks": {key: {**check, "method": "unverified"}}},
            {"reduction_checks": {key: {**check, "different": 1}}},
            {"fields": {**fields, key: {**fields[key], "nonfinite_pairs": 1}}},
            {"fields": {**fields, key: {**fields[key], "error": "missing"}}},
        ]:
            with self.assertRaises(ValueError):
                vision({**report, **altered})

    def test_raw_rpc_output(self):
        dest = self.root / "rpc"
        rows = np.arange(6656, dtype="<f4").tobytes()
        response = b"ready\nok\nok\n" + rows + b"ok\n"
        patches = bytes(4 * 1176 * 2)
        with patch("subprocess.run", return_value=CompletedProcess([], 0, response)) as runner:
            run_worker("worker", dest, 2, 2, patches)
        self.assertTrue(
            runner.call_args.kwargs["input"].endswith(b"vision 1 2 2\n" + patches + b"features\n")
        )
        self.assertEqual((dest / "features.f32").read_bytes(), rows)

    def test_native16_binds_both_manifests_and_worker_tensors(self):
        from checks.audit import vision
        from checks.native_vision import (
            CHECKPOINT_HASHES,
            SOURCE_HASHES,
            VERSIONS,
            digest,
            main,
            write_json,
        )

        shapes = layout(2, 2)
        for name, dims in shapes.items():
            data = bytes(int(np.prod(dims)) * (2 if name.endswith(".bf16") else 4))
            for folder in (self.ref, self.actual, self.local):
                (folder / name).write_bytes(data)
        hashes = {name: digest(self.actual / name) for name in shapes}
        paths = (self.ref / "manifest.json", self.local / "manifest.json")
        out = self.root / "report.json"
        argv = [
            "test",
            "--reference",
            self.ref,
            "--actual",
            self.actual,
            "--replay",
            self.local,
            "--report",
            out,
        ]

        def run(**policy):
            direct = (
                dict(
                    shapes=shapes,
                    versions=VERSIONS,
                    implementation_sha256=SOURCE_HASHES,
                    checkpoint_sha256=CHECKPOINT_HASHES,
                    source_sha256=hashes["patches.bf16"],
                    image_grid_thw=[[1, 2, 2]],
                    image_tokens=1,
                    attention="eager",
                    device="cuda:0",
                    preprocess_only=False,
                    replay_sha256=None,
                )
                | policy
            )
            write_json(paths[0], direct)
            write_json(paths[1], {**direct, "replay_sha256": hashes, "reduction_checks": {}})
            with patch("sys.argv", list(map(str, argv))), patch("builtins.print"):
                self.assertEqual(main(), 0)
            return json.loads(out.read_bytes())

        report = run()
        self.assertEqual(vision(report, native16=paths)["native_heads"], 16)
        for key in (
            "reference_manifest_sha256",
            "replay_manifest_sha256",
            "eager_head_batch",
            "head_batch_scope",
            "local_divergences",
        ):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                vision({k: v for k, v in report.items() if k != key}, native16=paths)
        row = report["fields"]["layer.49.output.bf16"]
        for item in (row, row["same_operands"]):
            with patch.dict(item, actual_sha256="f" * 64), self.assertRaises(ValueError):
                vision(report, native16=paths)
        for path in paths:
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                vision(report, native16=paths)
            path.write_bytes(original)
        other = run(checkpoint_sha256={**CHECKPOINT_HASHES, "config.json": "0" * 64})
        with self.assertRaises(ValueError):
            vision(other, native16=paths)
        split = run(eager_head_batch=4, head_batch_scope="full_attention")
        self.assertEqual(split["eager_head_batch"], 4)
        self.assertEqual(split["head_batch_scope"], "full_attention")
        with self.assertRaises(ValueError):
            vision(split, native16=paths)
        with self.assertRaises(ValueError):
            vision({**split, "eager_head_batch": None, "head_batch_scope": None}, native16=paths)
        with (self.actual / "features.f32").open("r+b") as f:
            f.write(b"\x01")
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            run()
        self.assertEqual(error.exception.code, 2)

    def test_rust_image(self):
        image = self.root / "source.png"
        patches = bytes(4 * 1176 * 2)

        def rust(command):
            self.assertEqual(command[:5], ["kotowari", "image", "--input", image, "--output"])
            command[-1].write_bytes(patches)
            return b'{"h":2,"w":2,"tokens":1}'

        with patch("subprocess.check_output", side_effect=rust):
            self.assertEqual(process_image(image, "kotowari"), (2, 2, patches))

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"), "requires checks/requirements-native.txt"
    )
    def test_perception_tree(self):
        import torch

        from checks.native_vision_reduction import perception_sum

        for count in (1, 2, 3, 4, 7, 8, 12, 16, 108):
            rows = (torch.arange(count * 6656).view(count, -1) % 8).float()
            self.assertTrue(torch.equal(perception_sum(rows), rows.sum(-1, keepdim=True)))

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"), "requires checks/requirements-native.txt"
    )
    def test_attention_control_shapes(self):
        import torch

        from checks.native_vision_reduction import tiled_attention

        # Meta dispatch observes the real strides of every call without a
        # multi-GiB allocation. The numeric checks below use CPU tensors.
        module = SimpleNamespace(num_heads=16, head_dim=96, scaling=96**-0.5)
        functional = torch.nn.functional
        for n, m, starts in (
            (1024, 1024, [0]),
            (3072, 3072, [0]),
            (3076, 256, [*range(0, 3072, 256), 2820]),
            (3080, 256, [*range(0, 3072, 256), 2824]),
            (3088, 256, [*range(0, 3072, 256), 2832]),
            (9900, 256, [*range(0, 9728, 256), 9644]),
            (16380, 256, [*range(0, 16128, 256), 16124]),
            (16384, 256, list(range(0, 16384, 256))),
        ):
            qkv = [torch.empty(n, 1536, dtype=torch.bfloat16, device="meta") for _ in range(3)]
            with (
                patch.object(torch, "bmm", wraps=torch.bmm) as product,
                patch.object(functional, "softmax", wraps=functional.softmax) as normalize,
            ):
                output = tiled_attention(module, qkv, [0, n])
            self.assertEqual(output.shape, (n, 1536))
            *qk, pv = product.call_args_list
            self.assertEqual(len(qk), len(starts))
            for call, j in zip(qk, starts, strict=True):
                x, y = call.args
                scores = call.kwargs["out"]
                self.assertEqual(x.storage_offset(), j * 1536)
                self.assertEqual(x.shape, (16, m, 96))
                self.assertEqual(y.shape, (16, 96, n))
                self.assertEqual(scores.shape, (16, m, n))
                self.assertEqual(scores.stride(), (m * n, n, 1))
                self.assertTrue(all(z.dtype == torch.bfloat16 for z in (x, y, scores)))
            self.assertEqual(normalize.call_count, len(starts))
            for call in normalize.call_args_list:
                (x,) = call.args
                self.assertEqual((x.shape, x.dtype), ((16, m, n), torch.bfloat16))
                self.assertEqual(call.kwargs, {"dim": -1, "dtype": torch.float32})
            # Require one complete native PV. Neither an alternate output
            # stride nor a per-tile GEMM can serve as a second candidate.
            p, v = pv.args
            self.assertFalse(pv.kwargs)
            self.assertEqual(p.shape, (16, n, n))
            self.assertEqual(p.stride(), (n * n, n, 1))
            self.assertEqual(v.shape, (16, n, 96))
            self.assertEqual(v.stride(), (96, 1536, 1))
            self.assertEqual((p.dtype, v.dtype), (torch.bfloat16, torch.bfloat16))

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"), "requires checks/requirements-native.txt"
    )
    def test_attention_tail_keeps_entire_key_domain(self):
        import torch

        from checks.native_vision_reduction import tiled_attention

        self.use_cpu_blas()
        module = SimpleNamespace(num_heads=1, head_dim=2, scaling=2**-0.5)
        for n in (3076, 3080):
            q = torch.ones(n, 2, dtype=torch.bfloat16)
            cycle = torch.arange(n) % 11
            q[:, 1] = cycle
            k, v = torch.full_like(q, -1000), torch.zeros_like(q)
            k[0], k[-1, 0], k[-1, 1] = 0.5, 7, 0
            v[0, 0], v[-1, 1] = 3, -2
            scores = (q[:11] @ k.T) * module.scaling
            expected = torch.softmax(scores, -1, dtype=torch.float32).to(q.dtype) @ v
            output = tiled_attention(module, [q, k, v], [0, n])
            self.assertTrue(torch.equal(output.view(torch.int16), expected[cycle].view(torch.int16)))
        for bounds in ([1, n], [0, n - 1], [0, 4, 4, n]):
            with self.assertRaises(ValueError):
                tiled_attention(module, [q, k, v], bounds)

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"), "requires checks/requirements-native.txt"
    )
    def test_native_capture_and_same_operand_replay(self):
        import torch
        from safetensors.torch import save_file
        from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

        from checks.native_vision_reduction import tiled_attention, witnesses

        self.use_cpu_blas()
        config = muse.MuseGlimmerConfig(
            dtype=torch.bfloat16,
            text_config={
                "vocab_size": 128,
                "hidden_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "pad_token_id": 0,
                "eos_token_id": 1,
                "bos_token_id": 2,
            },
            vision_config={
                "hidden_size": 16,
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "patch_size": 2,
                "intermediate_size": 24,
                "pos_emb_height": 2,
                "pos_emb_width": 2,
                "layer_types": ["window_attention", "full_attention"],
            },
            out_hidden_size=64,
            projector_hidden_size=20,
        )
        config.save_pretrained(self.root)
        with torch.inference_mode():
            torch.manual_seed(393)
            model = muse.MuseGlimmerModel._from_config(
                config, dtype=torch.bfloat16, attn_implementation="eager"
            )
            model.eval()
            weights = {"model." + k: v for k, v in model.state_dict().items() if k.startswith("vision_")}
            save_file(weights, self.root / "v.safetensors")
            index = {"weight_map": {k: "v.safetensors" for k in weights}}
            (self.root / "model.safetensors.index.json").write_text(json.dumps(index))
            loaded = load_model(self.root, "cpu")
            grid = torch.tensor([[1, 2, 4]])
            pixels = torch.randn(8, 24)
            native = model.get_image_features(pixel_values=pixels, image_grid_thw=grid).pooler_output[0]
            values = {}

            def capture(name, tensor):
                values[name] = tensor.clone()

            trace_forward(loaded, pixels, grid, capture)
            self.assertEqual(len(values), 31)
            self.assertTrue(torch.equal(values["normalized"].view(torch.int16), native.view(torch.int16)))
            split = {}
            trace_forward(loaded, pixels, grid, lambda k, v: split.update({k: v.clone()}), head_batch=1)
            self.assertEqual(split.keys(), values.keys())
            for key in values:
                self.assertTrue(torch.equal(values[key], split[key]), key)
            self.assertEqual(values["order"].tolist(), [0, 1, 4, 5, 2, 3, 6, 7])
            self.assertEqual(values["windows"].tolist(), [0, 4, 8])
            shapes = {}
            for key, value in values.items():
                ext = {torch.bfloat16: ".bf16", torch.int32: ".i32", torch.float32: ".f32"}[value.dtype]
                shapes[key + ext] = list(value.shape)
            trace_forward(loaded, pixels, grid, Trace(self.actual, shapes))
            checks = witnesses(loaded, grid, self.actual, shapes, ["embeddings.bf16", "normalized.bf16"])
            self.assertTrue(checks["embeddings.bf16"]["exact"])
            self.assertTrue(checks["normalized.bf16"]["exact"])
            layer = loaded.vision_tower.layers[0]
            attention = tiled_attention(layer.attn, [values["layer.0." + key] for key in "qkv"], [0, 4, 8])
            self.assertTrue(torch.equal(attention, values["layer.0.attention"]))
            # Perturb the worker's post-attention residual and q. These inputs
            # must reach both the norm2/MLP branches and the eager attention.
            for name in ("layer.0.attn_residual", "layer.0.q"):
                (self.actual / (name + ".bf16")).write_bytes(bytes(values[name].nbytes))
            replay = Trace(self.local, shapes, self.actual)
            trace_forward(loaded, pixels, grid, replay)
            self.assertFalse(replay.pending)
            self.assertEqual(len(replay.digests), len(shapes))
            expected = layer.mlp.fc2(values["layer.0.gelu"]) + torch.zeros_like(values["layer.0.output"])
            self.assertEqual(
                (self.local / "layer.0.output.bf16").read_bytes(),
                expected.view(torch.uint16).numpy().tobytes(),
            )
            self.assertNotEqual(
                (self.local / "layer.0.attention.bf16").read_bytes(),
                (self.actual / "layer.0.attention.bf16").read_bytes(),
            )
            key = "layer.0.attention.bf16"
            check = witnesses(loaded, grid, self.actual, shapes, [key])[key]
            self.assertGreater(check["different"], 0)
            self.assertFalse(reproduced_reduction(key, check))
            self.assertEqual(
                (self.local / "layer.1.output.bf16").read_bytes(),
                (self.actual / "layer.1.output.bf16").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
