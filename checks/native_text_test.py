"""CPU-only checks against an uninstrumented tiny Transformers model.

CUDA_VISIBLE_DEVICES='' python -m unittest checks.native_text_test -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

from checks import native_replay, native_text_coverage, native_text_tree
from checks import native_text as native
from checks.compare_traces import Field


class NativeTextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        torch.manual_seed(393)
        cfg = native.MuseGlimmerConfig(
            text_config=dict(
                hidden_size=32,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=4,
                head_dim=8,
                vocab_size=128,
                sliding_window=3,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
                rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            ),
            vision_config=dict(
                hidden_size=32, intermediate_size=96, num_hidden_layers=1, num_attention_heads=4
            ),
            projector_hidden_size=32,
            out_hidden_size=128,
            image_token_id=126,
            video_token_id=127,
        )
        cfg.save_pretrained(cls.root)
        cls.original = native.muse.MuseGlimmerForConditionalGeneration._from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
        weights = {
            name: value
            for name, value in cls.original.state_dict().items()
            if name.startswith("model.language_model.") or name == "lm_head.weight"
        }
        save_file(weights, cls.root / "tiny.safetensors")
        index = {"weight_map": dict.fromkeys(weights, "tiny.safetensors")}
        (cls.root / "model.safetensors.index.json").write_text(json.dumps(index))
        cls.prompts = {"a": [1, 22, 10, 7, 4, 91, 36], "b": [1, 35, 79, 7, 22, 44]}
        for name, ids in cls.prompts.items():
            np.array(ids, "<i4").tofile(cls.root / (name + ".bin"))

    def trace(self, name, prompts=("a", "b"), **options):
        args = SimpleNamespace(
            device=torch.device("cpu"),
            out=self.root / name,
            sp=False,
            strength=1.0,
            image=None,
            video=None,
            layer=None,
            replay=None,
            tail=0,
            prompts=[self.root / (key + ".bin") for key in prompts],
        )
        vars(args).update(options)
        native.run(args, self.root)
        return args.out

    def isolated(self, folder, image=None, video=None):
        args = SimpleNamespace(
            device=torch.device("cpu"),
            folder=folder,
            direction=self.root / "direction.bin",
            image=image,
            video=video,
        )
        return native_replay.run(args, self.root)

    def zero_capture(self, path):
        path.write_bytes(bytes(path.stat().st_size))
        manifest = path.parent / "manifest.json"
        m = json.loads(manifest.read_bytes())
        m["sha256_tensors"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(m))

    def test_packed_forward_and_replay(self):
        full = self.trace("full")
        replay = self.trace("replay", replay=full)
        tail = self.trace("tail", tail=2)
        for name, ids in self.prompts.items():
            with torch.inference_mode():
                direct = self.original(input_ids=torch.tensor([ids]), use_cache=False, return_dict=True)
            logits = direct.logits[0].view(torch.uint16).numpy()
            self.assertEqual((full / name / "logits.bf16").read_bytes(), logits.tobytes())
            self.assertEqual((tail / name / "logits.bf16").read_bytes(), logits[-2:].tobytes())
            manifest = json.loads((tail / name / "manifest.json").read_bytes())
            self.assertEqual(manifest["logits_rows"], 2)
            self.assertEqual(manifest["shapes"]["final.bf16"], [2, 32])
            self.assertEqual(manifest["shapes"]["layer.00.context.bf16"], [len(ids), 4, 8])
            self.assertEqual(len(manifest["shapes"]), 4 * 19 + 4)
            for file in (full / name).glob("*.bf16"):
                self.assertEqual(file.read_bytes(), (replay / name / file.name).read_bytes())

    def test_replay_reads_captured_residuals(self):
        source = self.trace("captured", prompts=("a",))
        residual = source / "a/layer.02.out.bf16"
        self.zero_capture(residual)
        replay = self.trace("mutated", prompts=("a",), replay=source)
        single = self.trace("single", prompts=("a",), replay=source, layer=3)
        manifest = json.loads((single / "a/manifest.json").read_bytes())
        expected_digest = hashlib.sha256(residual.read_bytes()).hexdigest()
        self.assertEqual(manifest["replay_sha256"], {residual.name: expected_digest})
        self.assertEqual(len(manifest["shapes"]), 19)
        for key in manifest["shapes"]:
            self.assertEqual((single / "a" / key).read_bytes(), (replay / "a" / key).read_bytes())
        out = (single / "a/layer.03.out.bf16").read_bytes()
        self.assertEqual(out, bytes(len(out)))
        self.assertNotEqual(out, (source / "a/layer.03.out.bf16").read_bytes())
        # The final norm independently re-reads the unmodified captured layer 3.
        self.assertEqual((replay / "a/logits.bf16").read_bytes(), (source / "a/logits.bf16").read_bytes())
        with self.assertRaises(ValueError):
            self.trace("mismatch", prompts=("a",), replay=source, sp=True)

    def test_sp_and_image(self):
        ids = [1, 126, 126, 34, 5]
        np.array(ids, "<i4").tofile(self.root / "image.bin")
        features = torch.randn(2, 32, dtype=torch.bfloat16).view(torch.uint16).numpy()
        image = self.root / "normalized.bf16"
        features.tofile(image)
        directions = self.root / "direction.bin"
        np.eye(3, 32, dtype="<f4").tofile(directions)
        folder = (
            self.trace("project", prompts=("image",), image=image, sp=True, direction=directions) / "image"
        )
        embed = np.fromfile(folder / "embed.bf16", "<u2").reshape(-1, 32)
        np.testing.assert_array_equal(embed[1:3], features)
        for i in range(4):
            before = np.fromfile(folder / f"layer.{i:02d}.ffn.bf16", "<u2").reshape(-1, 32)
            if i:
                self.assertTrue(before[:, i - 1].any())
                before[:, i - 1] = 0
            self.assertEqual(before.tobytes(), (folder / f"layer.{i:02d}.out.bf16").read_bytes())
        report = self.isolated(folder, image)
        self.assertEqual(report["status"], "exact")
        self.assertEqual(report["groups"]["sp"]["tensors"], 3)

    def test_mixed_media_native_forward_and_replay(self):
        ids = [1, 127, 33, 127, 126, 127, 126, 126, 2]
        np.array(ids, "<i4").tofile(self.root / "mixed.bin")
        # Compare the complete unhooked HF pixel-to-logit path to the streamed
        # text path given HF's actual post-projection image and video features.
        image = dict(
            pixel_values=torch.randn(12, 1176), image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 4]])
        )
        video = dict(
            pixel_values_videos=torch.randn(12, 1176), video_grid_thw=torch.tensor([[2, 2, 2], [1, 2, 2]])
        )
        with torch.inference_mode():
            direct = self.original(
                input_ids=torch.tensor([ids]), **image, **video, use_cache=False, return_dict=True
            )
            streams = dict(
                image=self.original.get_image_features(**image),
                video=self.original.get_video_features(**video),
            )
        paths = {}
        for kind, stream in streams.items():
            values = torch.cat(stream.pooler_output)
            paths[kind] = self.root / f"mixed-{kind}.bf16"
            values.view(torch.uint16).numpy().tofile(paths[kind])
        folder = self.trace("mixed-test", prompts=("mixed",), **paths) / "mixed"
        self.assertEqual(
            (folder / "logits.bf16").read_bytes(), direct.logits[0].view(torch.uint16).numpy().tobytes()
        )
        report = self.isolated(folder, **paths)
        self.assertEqual(report["status"], "exact")
        self.assertEqual(list(report["observations"]["embed"]["inputs"]), ["input_ids", "image", "video"])
        m = json.loads((folder / "manifest.json").read_bytes())
        embedding = np.fromfile(folder / "embed.bf16", "<u2").reshape(len(ids), 32)
        for kind, token in (("image", 126), ("video", 127)):
            data = paths[kind].read_bytes()
            self.assertEqual(embedding[np.array(ids) == token].tobytes(), data)
            self.assertEqual(report["sha256_" + kind], hashlib.sha256(data).hexdigest())
            name = kind + ".bf16"
            (folder / name).write_bytes(data)
            m["shapes"][name] = [3, 32]
            m["sha256_tensors"][name] = m["sha256_" + kind]
        # Merged CUDA traces include the original per-modality streams.
        m["derived"] = {}
        (folder / "manifest.json").write_text(json.dumps(m))
        self.assertEqual(self.isolated(folder)["status"], "exact")
        local = self.trace("mixed-layer", prompts=("mixed",), replay=folder.parent, layer=0) / "mixed"
        self.assertEqual(
            (local / "layer.00.out.bf16").read_bytes(), (folder / "layer.00.out.bf16").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "Different external video"):
            self.isolated(folder, video=paths["image"])
        m["shapes"]["video.bf16"] = [2, 48]
        (folder / "manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "video shape"):
            self.isolated(folder)

    def test_video_prompt_boundaries(self):
        prompts = ("clip-a", "clip-b")
        for prompt, ids in zip(prompts, ([127, 1, 127], [2, 127])):
            np.array(ids, "<i4").tofile(self.root / (prompt + ".bin"))
        path = self.root / "video-only.bf16"
        data = torch.randn(3, 32, dtype=torch.bfloat16).view(torch.uint16).numpy()
        data.tofile(path)
        out = self.trace("clips", prompts=prompts, video=path)
        for prompt, part in zip(prompts, (data[:2], data[2:])):
            m = json.loads((out / prompt / "manifest.json").read_bytes())
            self.assertEqual(m["sha256_video"], hashlib.sha256(part).hexdigest())
            self.assertNotIn("sha256_image", m)
        with self.assertRaisesRegex(ValueError, "Expected 3 video"):
            self.trace("missing", prompts=prompts)
        with self.assertRaisesRegex(ValueError, "Expected 0 image"):
            self.trace("excess", prompts=prompts, image=path, video=path)
        data[:1].tofile(path)
        with self.assertRaisesRegex(ValueError, "BF16 shape"):
            self.trace("short", prompts=prompts, video=path)

    def test_video_capture_sidecar_is_bound_to_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "normalized.bf16"
            bits = np.arange(64, dtype="<u2").reshape(2, 32)
            bits.tofile(path)
            source = dict(
                video_grid_thw=[[2, 2, 2]],
                shapes={path.name: [2, 32]},
                sha256_tensors={path.name: native.sha256(bits)},
            )
            (root / "manifest.json").write_text(json.dumps(source))
            self.assertEqual(native.feature_data(path, "video", [2, 32]), bits.tobytes())
            with self.assertRaisesRegex(ValueError, "type or shape"):
                native.feature_data(path, "image", [2, 32])
            bits[::-1].tofile(path)
            with self.assertRaisesRegex(ValueError, "capture digest"):
                native.feature_data(path, "video", [2, 32])

    def test_isolated_replay_tracks_both_residual_uses(self):
        folder = self.trace("isolated", prompts=("a",), tail=2) / "a"
        report = self.isolated(folder)
        self.assertEqual(report["changed_tensors"], 0)
        self.assertEqual(report["groups"]["q_norm_scale_rope"]["tensors"], 3)
        self.assertEqual(report["groups"]["q_norm_scale"]["tensors"], 1)
        self.assertEqual(report["groups"]["softcap"]["elements"], 2 * 128)
        residual = folder / "layer.00.attn.bf16"
        self.zero_capture(residual)
        report = self.isolated(folder)
        changed = {key for key, row in report["observations"].items() if row["different"]}
        self.assertEqual(changed, {"layer.00.attn", "layer.00.mlp_pre", "layer.00.ffn"})

    def test_isolated_pointwise_check_and_digest(self):
        folder = self.trace("isolated_gate", prompts=("a",)) / "a"
        gate = folder / "layer.01.gate_raw.bf16"
        expected = hashlib.sha256(gate.read_bytes()).hexdigest()
        self.zero_capture(gate)
        report = self.isolated(folder)
        self.assertEqual(report["pointwise_mismatches"], ["layer.01.gated"])
        self.assertEqual(report["changed_tensors"], 2)
        manifest_path = folder / "manifest.json"
        m = json.loads(manifest_path.read_bytes())
        m["sha256_tensors"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.glob("*.bf16")
        }
        m["sha256_tensors"][gate.name] = expected
        manifest_path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "gate_raw"):
            self.isolated(folder)

    def test_thread_and_warp_order(self):
        # Independent all-lane XOR implementation. The replay only keeps lane 0.
        def warps(values):
            lanes = np.arange(32)
            for distance in (16, 8, 4, 2, 1):
                values = values + values[:, lanes ^ distance]
            return values[:, 0]

        rng = np.random.default_rng(393)
        for length, width in ((128, 64), (6656, 512)):
            values = rng.normal(size=length).astype("<f4") ** 2
            lanes = np.zeros(width, "<f4")
            for i, value in enumerate(values):
                lanes[i % width] += value
            block = np.zeros((1, 32), "<f4")
            block[0, : width // 32] = warps(lanes.reshape(-1, 32))
            target = warps(block)[0] * np.float32(1 / length)
            measured = native_text_tree.tree_mean(torch.from_numpy(values), -1, True)
            self.assertEqual(measured.item(), float(target))


class CoverageTest(unittest.TestCase):
    def test_media_provenance_across_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            m = dict(input_ids=[200091, 5, 200092, 200091], shapes={}, sha256_tensors={})
            digests = {}
            for kind, count in (("video", 2), ("image", 1)):
                key = kind + ".bf16"
                data = np.full((count, 6656), 0x3F80 + count, dtype="<u2")
                data.tofile(folder / key)
                m["shapes"][key] = list(data.shape)
                m["sha256_tensors"][key] = digests["sha256_" + kind] = native.sha256(data)
            m.update(digests)
            reports = {name: digests.copy() for name in ("replay", "tree", "linear")}
            check = native_text_coverage.media_evidence
            self.assertEqual(check(folder, m, digests, reports), {"image": 1, "video": 2})
            for name in reports:
                reports[name]["sha256_video"] = digests["sha256_image"]
                with self.assertRaisesRegex(ValueError, "Different video"):
                    check(folder, m, digests, reports)
                reports[name] = digests.copy()
            m["shapes"]["video.bf16"] = [1, 13312]
            with self.assertRaisesRegex(ValueError, "shape"):
                check(folder, m, digests, reports)
            del m["shapes"]["video.bf16"], reports["tree"]["sha256_image"]
            m["input_ids"] = [200092]
            del m["sha256_video"], m["sha256_tensors"]["video.bf16"], digests["sha256_video"]
            for report in reports.values():
                del report["sha256_video"]
            (folder / "video.bf16").unlink()
            self.assertEqual(check(folder, m, digests, reports), {"image": 1})

    def test_complete_graph(self):
        for sp, trees, pointwise in ((0, 314, 209), (1, 365, 158)):
            plan = list(native_text_coverage.graph(sp, False))
            families = [part for _, part, _, _ in plan]
            self.assertEqual(len(plan), 992)
            self.assertEqual(families.count("tree"), trees)
            self.assertEqual(families.count("pointwise"), pointwise)
            self.assertEqual(families.count("attention"), 52)
            self.assertEqual(families.count("linear"), 417)
            for image, deps in ((False, ["video"]), (True, ["image", "video"])):
                mixed = list(native_text_coverage.graph(sp, image, video=True))
                self.assertEqual(mixed[0][3], ["input_ids", *deps])
                self.assertEqual(mixed[1:], plan[1:])
            names = {field.name for field in native_text_coverage.fields(sp)}
            actual = {key for key, *_ in plan}
            native_text_coverage.check_keys(actual, names, "test")
            actual.remove("layer.51.out")
            with self.assertRaisesRegex(ValueError, "layer.51.out"):
                native_text_coverage.check_keys(actual, names, "test")

    def test_reject_tampered_witness(self):
        digest = "ab" * 32
        row = dict(elements=4, different=0, operation="rms", sha256_native_bytes=digest)
        witness = dict(
            **row,
            method="512x13",
            exact=True,
            unexplained=0,
            newly_different=0,
            sha256_tree_bytes=digest,
        )

        def check(**changes):
            evidence = {"tree": {"observations": {"final": {**witness, **changes}}}}
            return native_text_coverage.check_witness("final", "tree", row, evidence, digest, [1, 4], 0)

        self.assertEqual(check(), (digest, 0))
        for changes in (
            dict(exact=False),
            dict(sha256_tree_bytes="df" * 32),
            dict(different=1),
            dict(method="64x2"),
            dict(unexplained=1),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(**changes)

    def test_reject_partial_products(self):
        digest = "12" * 32
        other = "34" * 32
        row = dict(
            elements=4,
            different=1,
            operation="linear",
            inputs=["final"],
            sha256_native_bytes=digest,
            first_index=[0, 1],
            native_bits="3f80",
            recorded_bits="3f81",
        )
        witness = dict(
            **row,
            source="final",
            shape=[1, 4],
            sha256_merged_bytes=other,
            checked_products=6656,
            split_k=False,
            rank_elements=[2, 2],
            rank_sha256=["56" * 32, "78" * 32],
            full_gemm_native_different=0,
        )
        evidence = {"linear": {"observations": {"raw_logits": witness}}}
        args = "raw_logits", "linear", row, evidence, other, [1, 4], 6656
        self.assertEqual(native_text_coverage.check_witness(*args), (digest, 0))
        witness["checked_products"] -= 1
        with self.assertRaisesRegex(ValueError, "Unchecked dot"):
            native_text_coverage.check_witness(*args)

    def test_paired_visual_controls(self):
        # A different untiled FP32 store is retained, even when both mandatory
        # controls exactly reproduce the native BF16 projection.
        native_hash = "ab" * 32
        witness = dict(
            sha256_native_bytes=native_hash,
            sha256_full_bf16=native_hash,
            sha256_full_fp32_rounded="01" * 32,
            sha256_control_fp32_rounded=native_hash,
            sha256_merged_bytes="34" * 32,
            full_gemm_native_different=0,
            full_bf16_native_different=0,
            full_fp32_native_different=3,
            control_fp32_native_different=0,
            extra_control_products=6656,
            fp32_control_tile=[64, 4096],
            different=2,
            rank_elements=[563200, 563200],
            rank_bf16_native_different=[0, 0],
            rank_bf16_vs_rounded_accumulator=[2, 3],
            rank_bf16_sha256=["12" * 32, "23" * 32],
            native_bits="3f80",
            full_bf16="3f80",
            control_fp32="3f804000",
        )

        def check(**changes):
            native_text_coverage.paired_controls(
                "layer.00.q_raw", {**witness, **changes}, [275, 32, 128], 6656
            )

        check()
        for changes in (
            dict(sha256_full_bf16="cd" * 32),
            dict(sha256_control_fp32_rounded="00" * 32),
            dict(sha256_full_fp32_rounded=native_hash),
            dict(rank_bf16_native_different=[1, 0]),
            dict(rank_bf16_sha256=["bad", native_hash]),
            dict(rank_bf16_vs_rounded_accumulator=[2]),
            dict(full_gemm_native_different=1),
            dict(fp32_control_tile=None),
            dict(fp32_control_tile=[32, 4096]),
            dict(extra_control_products=0),
            dict(extra_control_products=6660),
            dict(control_fp32="3f819999"),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(**changes)

    def test_dynamic_libraries_and_missing_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            libs = {}
            for name in ("libcublas.so.13", "libcublasLt.so.13"):
                data = name.encode()
                (directory / name).write_bytes(data)
                libs[name] = dict(path=str(directory / name), sha256=hashlib.sha256(data).hexdigest())
            old = dict(
                observations={"x": {}}, native_hashes=0, dynamic_libraries=libs, tile=1024, up_rows=0
            )
            args = SimpleNamespace(blas_dir=directory, cuda=None, require_paired=False)

            def build(report):
                return native_text_coverage.LinearEvidence(report, {}, {"observations": {"x": {}}}, args)

            self.assertFalse(build(old).paired)
            with self.assertRaisesRegex(ValueError, "Incomplete paired"):
                build(dict(old, native_workspace_bytes=0))
            args.require_paired = True
            with self.assertRaisesRegex(ValueError, "controls required"):
                build(old)
            args.require_paired = False
            (directory / "libcublas.so.13").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Wrong libcublas"):
                build(old)

    def test_projection_schedules(self):
        h = "model.language_model.layers.0."
        for key, t, n, k, rank_n, rank_k, weight, tile, up_rows in (
            ("layer.00.k_raw", 8, 256, 6656, 4352, 6656, h + "self_attn.k_proj.weight", 0, 0),
            ("layer.00.up", 2049, 19968, 6656, 19968, 6656, h + "mlp.up_proj.weight", 512, 512),
            ("layer.00.down_raw", 2049, 6656, 19968, 6656, 9984, h + "mlp.down_proj.weight", 1024, 0),
            ("raw_logits", 4, 202048, 6656, 25256, 6656, "lm_head.weight", 0, 0),
        ):
            w = dict(
                rank_shape=[t, rank_n, rank_k],
                weight=weight,
                split_k=rank_k != k,
                kernel="narrow" if t <= 16 else "cublasGemmEx",
                parts=4 if key == "raw_logits" else 1,
                tile=tile,
            )
            native_text_coverage.check_schedule(key, w, [t, n], k, 1024, up_rows)
            with self.assertRaisesRegex(ValueError, "schedule"):
                native_text_coverage.check_schedule(key, dict(w, tile=tile + 1), [t, n], k, 1024, up_rows)

    def test_raw_rank_inputs_and_sums(self):
        # Two rank inputs concatenate. The FP32 partials must be added before
        # one BF16 rounding. Rounding the left partial first would lose 0.002.
        x = np.array([[1, 2, 3, 4]], "<f4").view("<u4")
        left = np.array([[1.002, -0.5]], "<f4")
        right = np.array([[-1.0, 0.75]], "<f4")
        ranks = [left.view("<u4"), right.view("<u4")]
        combined = torch.from_numpy(left + right).bfloat16().view(torch.uint16).numpy()
        field = Field("o_raw", (2,), "sum", "acc_o")
        inputs = np.split(x.copy(), 2, axis=1)
        files = {"gated.bf16": inputs, "acc_o.f32": ranks}
        source_hash = native.sha256((x >> 16).astype("<u2"))
        report = dict(
            observations={"o_raw": {}},
            native_hashes=0,
        )
        args = SimpleNamespace(require_paired=False, cuda=None, blas_dir=None)
        evidence = native_text_coverage.LinearEvidence(
            report,
            {"sha256_tensors": {"gated.bf16": source_hash}},
            {"observations": {"o_raw": {}}},
            args,
        )
        evidence.engine = SimpleNamespace(ranks=lambda name, shape: files[name])
        w = dict(
            source="gated",
            split_k=True,
            rank_sha256=[native.sha256(x) for x in ranks],
            sha256_merged_bytes=native.sha256(combined),
            different=0,
        )
        evidence.raw_ranks(field, w, [1, 2], 4)
        with self.assertRaisesRegex(ValueError, "Different raw ranks"):
            evidence.raw_ranks(field, dict(w, rank_sha256=w["rank_sha256"][::-1]), [1, 2], 4)
        with self.assertRaisesRegex(ValueError, "Wrong rank reconstruction"):
            evidence.raw_ranks(field, dict(w, sha256_merged_bytes="de" * 32), [1, 2], 4)
        evidence.sources.clear()
        inputs[1][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "Different raw linear operand"):
            evidence.raw_ranks(field, w, [1, 2], 4)
