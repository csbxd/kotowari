"""CPU fixtures for the paired trace validator. No checkpoint or CUDA required."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from checks import compare_traces as ct


def manifest(folder, data):
    (folder / "manifest.json").write_text(json.dumps(data))


def change(folder, name, index, bits):
    x = np.memmap(folder / name, mode="r+", dtype="<u2" if name.endswith(".bf16") else "<u4")
    x[index] = bits
    x.flush()


class CompareTests(unittest.TestCase):
    def setUp(self):
        small = patch.multiple(ct, LAYERS=2, H=4, FFN=8, VOCAB=12, Q=(4, 2), KV=(2, 2))
        small.start()
        self.addCleanup(small.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cuda, self.native, self.export, self.replay = [
            root / p for p in ("cuda", "hf", "merged", "local")
        ]

    def fixtures(self, ids=(3, 4), sp=0.0, tail=None, version=1):
        n, rows = len(ids), tail or len(ids)
        ids = list(ids)
        self.native.mkdir()
        for rank in range(2):
            (self.cuda / f"rank{rank}").mkdir(parents=True)
        m = {
            "format": version,
            "sp": sp,
            "mode": 1,
            "raw": 0,
            "shapes": {},
            "input_ids": ids,
            "logits_rows": rows,
        }
        ref = {
            "sp": sp,
            "shapes": {},
            "input_ids": ids,
            "logits_rows": rows,
            "implementation": "eager",
            "transformers": "5.19.0",
            "torch": "fixture",
            "device": "cpu",
            "packed_lengths": [n],
            "sha256_prompt": ct.sha(np.array(ids, dtype="<i4").tobytes()),
            "layer": None,
            "replay_sha256": None,
            "sha256_config": "a" * 64,
            "sha256_index": "b" * 64,
            "sha256_modeling": ct.MODELING_SHA256,
        }
        if sp:
            directions = np.ones((ct.LAYERS - 1, ct.H), dtype="<f4")
            ref["sha256_directions"] = ct.sha(directions)
            for r in range(2):
                name = f"rank{r}/directions.f32"
                directions.tofile(self.cuda / name)
                m["shapes"][name] = list(directions.shape)
        embedding = np.full((n, ct.H), 0x3F80, dtype="<u2")
        for kind, token in ct.MEDIA.items():
            if token in ids:
                selected = np.asarray(ids) == token
                base = 0x3F80 if kind == "image" else 0x4000
                embedding[selected] = (base + np.arange(ids.count(token)))[:, None]
                values = embedding[selected]
                values.tofile(self.cuda / (kind + ".bf16"))
                ref["sha256_" + kind] = ct.sha(values)
                m["shapes"][kind + ".bf16"] = list(values.shape)
        for f in ct.fields(sp, residual_f32=version == 1):
            t = rows if f.name in {"final", "raw_logits", "logits"} else n
            shape = f.shape(t)
            expected = np.full(shape, 0x3F80, dtype="<u2")
            if f.name == "embed":
                expected = embedding
            if f.layout == "split":
                expected[:, shape[1] // 2 :] = 0x4000
            expected.tofile(self.native / f.native)
            ref["shapes"][f.native] = shape
            for r in range(2):
                key = f"rank{r}/{f.source}"
                local = f.shape(t, local=True)
                # Independent known data. 1 + a tiny FP32 tail rounds to
                # 1 at declared casts. TP partials sum to 1 in FP32.
                bits = 0x4000 if r and f.layout == "split" else 0x3F80
                if f.source.endswith(".bf16"):
                    x = np.full(local, bits, dtype="<u2")
                elif f.layout == "sum":
                    x = np.full(local, (0.25, 0.75)[r], dtype="<f4")
                else:
                    x = np.full(local, (bits << 16) + bool(f.accumulator), dtype="<u4")
                if f.name == "embed":
                    x = embedding if version == 2 else embedding.astype("<u4") << 16
                x.tofile(self.cuda / key)
                m["shapes"][key] = local
        manifest(self.cuda, m)
        manifest(self.native, ref)
        return ct.Engine(self.cuda)

    def cli(self, *args):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = ct.main([str(a) for a in args])
        return code, json.loads(buffer.getvalue())

    def test_complete_trace_and_lossless_export(self):
        engine = self.fixtures(sp=1.0)
        code, report = self.cli("compare", self.native, self.cuda)
        self.assertEqual((code, report["status"]), (0, "exact"))
        fields = report["native"]["tensors"]
        self.assertEqual(len(fields), 2 * 19 + 4)
        self.assertEqual(fields["raw_logits"]["nonzero_low16"], 24)
        self.assertTrue(fields["raw_logits"]["derived"])
        self.assertFalse(fields["logits"]["derived"])
        self.assertEqual(fields["layer.00.o_raw"]["layout"], "sum")
        self.assertIn("pointwise", fields["layer.00.out"])
        self.assertNotIn("pointwise", fields["layer.01.out"])
        ct.merge(engine, self.export)
        merged = ct.read_manifest(self.export)
        self.assertEqual(set(merged["sha256_tensors"]), set(merged["shapes"]))
        for path in self.native.glob("*.bf16"):
            self.assertEqual(path.read_bytes(), (self.export / path.name).read_bytes())
            self.assertEqual(ct.sha(path.read_bytes()), merged["sha256_tensors"][path.name])
        with self.assertRaises(FileExistsError):
            ct.merge(engine, self.export)

    def test_native_bf16_residuals(self):
        engine = self.fixtures(ids=(3, 5, 4), sp=1.0, version=2)
        shapes = engine.shapes
        for name in ("embed", "layer.00.attn", "layer.01.ffn", "layer.01.out"):
            self.assertIn(f"rank0/{name}.bf16", shapes)
            self.assertNotIn(f"rank0/{name}.f32", shapes)
        self.assertIn("rank0/logits.f32", shapes)
        self.assertIn("rank1/layer.00.acc_o.f32", shapes)
        code, report = self.cli("compare", self.native, self.cuda)
        self.assertEqual((code, report["status"]), (0, "exact"))
        ct.merge(engine, self.export)
        for path in self.native.glob("*.bf16"):
            self.assertEqual(path.read_bytes(), (self.export / path.name).read_bytes())
        change(self.cuda, "rank1/embed.bf16", 0, 0xBF80)
        with self.assertRaisesRegex(ValueError, "Replica mismatch"):
            ct.merge(engine, self.replay)

    def test_low_bits_not_discarded_on_observed_fp32(self):
        engine = self.fixtures()
        change(self.cuda, "rank1/logits.f32", 7, 0x40000001)
        code, report = self.cli("compare", self.native, self.cuda)
        self.assertEqual(code, 1)
        diff = report["native"]["first_divergence"]
        self.assertEqual((diff["name"], diff["index"], diff["rank"]), ("logits", [1, 7], 1))
        self.assertEqual(diff["actual_bits"], "40000001")
        self.assertEqual(report["native"]["pointwise_mismatches"], 1)
        with self.assertRaisesRegex(ValueError, "not representable"):
            ct.merge(engine, self.export)
        self.assertFalse((self.export / "manifest.json").exists())

    def test_signed_zero_and_replica_mismatch(self):
        engine = self.fixtures()
        change(self.native, "embed.bf16", 0, 0)
        change(self.cuda, "rank0/embed.f32", 0, 0)
        change(self.cuda, "rank1/embed.f32", 0, 0x80000000)
        report = ct.compare(engine, self.native)["native"]
        self.assertEqual(report["replica_mismatches"], 1)
        self.assertEqual(report["first_divergence"]["comparison"], "rank0_vs_rank1")
        self.assertEqual(report["status"], "different")
        with self.assertRaisesRegex(ValueError, "Replica mismatch"):
            ct.merge(engine, self.export)
        change(self.cuda, "rank0/embed.f32", 0, 0x80000000)
        report = ct.compare(engine, self.native)["native"]
        self.assertEqual(report["observed_mismatches"], 1)
        self.assertEqual(report["tensors"]["embed"]["max_abs"], 0.0)

    def test_pointwise_evidence_is_per_element(self):
        engine = self.fixtures()
        change(self.native, "layer.00.up.bf16", 0, 0x4040)
        for i in [0, 1]:
            change(self.native, "layer.00.down_in.bf16", i, 0x4040)
        result = ct.compare(engine, self.native)["native"]
        self.assertEqual(result["first_divergence"]["name"], "layer.00.up")
        self.assertEqual(result["first_observed_divergence"]["name"], "layer.00.down_in")
        self.assertEqual(result["first_pointwise_divergence"]["index"], [0, 1])
        self.assertEqual(result["pointwise_mismatches"], 1)
        self.assertEqual(result["mismatches"], 3)

    def test_nonfinite_incomplete_or_wrong_dtype_is_invalid(self):
        self.fixtures()
        for name, bits in [("rank0/embed.f32", 0x7FC00000), ("rank1/layer.01.v.bf16", 0x7F80)]:
            raw = (self.cuda / name).read_bytes()
            change(self.cuda, name, 0, bits)
            code, report = self.cli("compare", self.native, self.cuda)
            self.assertEqual(code, 2)
            self.assertIn("Non-finite", report["error"])
            (self.cuda / name).write_bytes(raw)
        (self.native / "logits.bf16").write_bytes(b"")
        self.assertEqual(self.cli("compare", self.native, self.cuda)[0], 2)
        m = ct.read_manifest(self.cuda)
        m["shapes"]["rank0/logits.bf16"] = m["shapes"].pop("rank0/logits.f32")
        manifest(self.cuda, m)
        with self.assertRaisesRegex(ValueError, "tensor set"):
            ct.Engine(self.cuda)

    def test_full_and_targeted_replay_are_bound_to_original_inputs(self):
        engine = self.fixtures()
        ct.merge(engine, self.export)
        shutil.copytree(self.native, self.replay)
        m = ct.read_manifest(self.replay)
        m["replay_sha256"] = {
            k: ct.sha((self.export / k).read_bytes())
            for k in ("embed.bf16", "layer.00.out.bf16", "layer.01.out.bf16")
        }
        manifest(self.replay, m)
        self.assertEqual(ct.compare(engine, self.native, self.replay)["status"], "exact")
        m["layer"] = 1
        m["shapes"] = {k: v for k, v in m["shapes"].items() if k.startswith("layer.01.")}
        m["replay_sha256"] = {"layer.00.out.bf16": m["replay_sha256"]["layer.00.out.bf16"]}
        manifest(self.replay, m)
        change(self.replay, "layer.01.pre.bf16", 0, 0x4000)
        report = ct.compare(engine, self.native, self.replay)
        self.assertEqual(report["status"], "different")
        self.assertEqual(len(report["replay"]["tensors"]), 19)
        self.assertEqual(report["native"]["status"], "exact")
        m["replay_sha256"]["layer.00.out.bf16"] = "d" * 64
        manifest(self.replay, m)
        with self.assertRaisesRegex(ValueError, "did not consume"):
            ct.compare(engine, self.native, self.replay)

    @patch.object(ct, "VOCAB", 202048)
    def test_image_and_tail_coordinates(self):
        engine = self.fixtures(ids=[200092] + [4] * 128, tail=1)
        ct.merge(engine, self.export)
        merged = ct.read_manifest(self.export)
        self.assertEqual(merged["sha256_image"], merged["sha256_tensors"]["image.bf16"])
        self.assertEqual((self.cuda / "image.bf16").read_bytes(), (self.export / "image.bf16").read_bytes())
        change(self.cuda, "rank0/logits.f32", 0, 0x40000000)
        report = ct.compare(engine, self.native)
        self.assertEqual(report["native"]["first_divergence"]["position"], 128)
        self.assertEqual(report["native"]["first_pointwise_divergence"]["position"], 128)
        self.assertEqual(report["native"]["tensors"]["logits"]["elements"], 202048)
        change(self.cuda, "image.bf16", 1, 0x4040)
        with self.assertRaisesRegex(ValueError, "visual inputs"):
            ct.compare(ct.Engine(self.cuda), self.native)

    @patch.object(ct, "VOCAB", 202048)
    def test_mixed_media_order_and_source(self):
        engine = self.fixtures(ids=[200091, 200091, 3, 200092, 200091, 200092, 4, 200092], version=2)
        self.assertEqual(ct.compare(engine, self.native)["status"], "exact")
        ct.merge(engine, self.export)
        m = ct.read_manifest(self.export)
        for kind in ("image", "video"):
            key = kind + ".bf16"
            data = (self.cuda / key).read_bytes()
            self.assertEqual((self.export / key).read_bytes(), data)
            self.assertEqual(m["shapes"][key], [3, ct.H])
            self.assertEqual(ct.sha(data), m["sha256_" + kind])
            self.assertEqual(ct.sha(data), m["sha256_tensors"][key])
        self.assertNotEqual(m["sha256_video"], m["sha256_image"])
        ref = ct.read_manifest(self.native)
        manifest(self.native, {**ref, "sha256_video": ref["sha256_image"]})
        with self.assertRaisesRegex(ValueError, "visual inputs"):
            ct.compare(engine, self.native)
        manifest(self.native, ref)
        for rank in (0, 1):
            change(self.cuda, f"rank{rank}/embed.bf16", 0, 0x4001)
        with self.assertRaisesRegex(ValueError, "video embedding rows"):
            ct.merge(engine, self.replay)
        self.assertFalse((self.replay / "manifest.json").exists())

    @patch.object(ct, "VOCAB", 202048)
    def test_video_shape_and_stale_bytes(self):
        engine = self.fixtures(ids=[200091, 4, 200091], version=2)
        self.assertNotIn("sha256_image", engine.info)
        self.assertEqual(ct.compare(engine, self.native)["status"], "exact")
        video = self.cuda / "video.bf16"
        data = video.read_bytes()
        video.write_bytes(data[::-1])
        with self.assertRaisesRegex(ValueError, "changed during merge"):
            ct.merge(engine, self.export)
        for bad in (data[:-2], data + b"\x00\x00", b"\x80\x7f" + data[2:]):
            video.write_bytes(bad)
            self.assertEqual(self.cli("compare", self.native, self.cuda)[0], 2)
        video.write_bytes(data)
        m = ct.read_manifest(self.cuda)
        m["shapes"]["video.bf16"] = [1, ct.H * 2]
        manifest(self.cuda, m)
        with self.assertRaisesRegex(ValueError, "shape"):
            ct.Engine(self.cuda)
        video.unlink()
        self.assertEqual(self.cli("compare", self.native, self.cuda)[0], 2)

    @unittest.skipUnless(shutil.which("c++"), "requires a host C++17 compiler")
    @patch.object(ct, "VOCAB", 202048)
    def test_offline_media_injection_host_only(self):
        # Compile the actual host-only trace input code. No CUDA runtime or
        # kernel is involved. A repeated modality must resume at its next row.
        source = r"""
#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>
#define KOTOWARI_TRACE
#define REQ(x) do { if (!(x)) throw 1; } while (0)
#define CHECK(...) ((void)0)
using B = unsigned short;
using cudaStream_t = int;
constexpr int H = 4, G = 8, A = 2, F = 4;
#include "cuda/trace.cuh"
struct Media { int start; std::vector<uint16_t> rows; };
int main() try {
    std::vector<int> ids{200091, 200091, 42, 200092, 200091, 200092, 200092};
    std::vector<Media> media;
    int tail;
    prefill_trace.begin(ids, 0, 0, 0, false, 1, 128, tail, media);
    for (const auto &m : media) {
        std::cout << m.start;
        for (size_t i = 0; i < m.rows.size(); i += H)
            std::cout << ' ' << m.rows[i];
        std::cout << '\n';
    }
    prefill_trace.commit(media);
    return !media.empty();
} catch (...) { return 2; }
"""
        root = self.cuda.parent
        binary = root / "trace-host"
        repo = Path(__file__).resolve().parents[1]
        subprocess.run(
            ["c++", "-std=c++17", "-I", str(repo), "-x", "c++", "-", "-o", str(binary)],
            input=source,
            text=True,
            check=True,
        )
        env = {"KOTOWARI_TRACE_DIR": str(self.cuda)}
        for kind, start in (("image", 10), ("video", 20)):
            path = root / (kind + ".bf16")
            np.arange(start, start + 3, dtype="<u2").repeat(4).tofile(path)
            env["KOTOWARI_TRACE_" + kind.upper()] = str(path)
        result = subprocess.run([binary], env=env, text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.splitlines(), ["0 20 21", "3 10", "4 22", "5 11 12"])
        shapes = ct.read_manifest(self.cuda / "0")["shapes"]
        self.assertEqual(shapes, {"image.bf16": [3, 4], "video.bf16": [3, 4]})
        env["KOTOWARI_TRACE_DIR"] = str(self.export)
        del env["KOTOWARI_TRACE_VIDEO"]
        self.assertEqual(subprocess.run([binary], env=env).returncode, 2)
        self.assertFalse((self.export / "0/manifest.json").exists())

    def test_case_and_shape_validation(self):
        engine = self.fixtures(sp=1.0)
        original = ct.read_manifest(self.native)
        for key, value in [
            ("sp", 0.0),
            ("input_ids", [3, 5]),
            ("sha256_directions", "e" * 64),
            ("sha256_prompt", "f" * 64),
            ("logits_rows", 1),
            ("implementation", "mock"),
            ("packed_lengths", [1]),
            ("sha256_modeling", "a" * 64),
            ("allow_bf16_reduced_precision_reduction", True),
            ("float32_matmul_precision", "high"),
        ]:
            manifest(self.native, {**original, key: value})
            with self.assertRaises(ValueError):
                ct.compare(engine, self.native)
        original["shapes"]["layer.00.q.bf16"] = [2, 2, 4]
        manifest(self.native, original)
        with self.assertRaisesRegex(ValueError, "shape"):
            ct.compare(engine, self.native)

    def test_cast_ties(self):
        bits = np.array([0x3F808000, 0x3F818000, 0xBF818000, 0x80000000], dtype="<u4")
        np.testing.assert_array_equal(ct.cast_bf16(bits), [0x3F800000, 0x3F820000, 0xBF820000, 0x80000000])

    def test_reject_duplicate_manifest_fields_and_missing_rank(self):
        self.fixtures()
        path = self.cuda / "manifest.json"
        original = path.read_text()
        path.write_text('{"format":1,' + original[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ct.Engine(self.cuda)
        path.write_text(original)
        (self.cuda / "rank1/logits.f32").unlink()
        self.assertEqual(self.cli("compare", self.native, self.cuda)[0], 2)


if __name__ == "__main__":
    unittest.main()
