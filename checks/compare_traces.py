"""Compare one offline two-rank trace with the native BF16 trace of the same prompt.

python -m checks.compare_traces merge validation/cuda/0 validation/merged/code
python -m checks.compare_traces compare validation/hf/code validation/cuda/0 [--replay validation/local/code]

Exit 0 requires exact agreement. Exit 1 reports unexplained differences, exit 2
means the traces could not be paired. No distance threshold establishes a cause.
"""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAYERS, H, FFN, VOCAB = 52, 6656, 19968, 202048
Q, KV = (32, 128), (2, 128)
MEDIA = {"image": 200092, "video": 200091}
# Also checked at capture by native_text. Keep comparison independent of torch.
MODELING_SHA256 = "2dd688c837bb0ec1f2dd968edaf440953d15b3121e58b1b097c6d78bbdc65399"


@dataclass(frozen=True)
class Field:
    name: str
    dims: tuple
    layout: str = "replica"
    accumulator: str = ""
    # Each listed operand maps one-to-one to output elements, in token order.
    pointwise: tuple = ()
    widened: bool = False

    @property
    def source(self):
        if self.accumulator:
            return self.accumulator + ".f32"
        return self.name + (".f32" if self.widened else ".bf16")

    @property
    def native(self):
        return self.name + ".bf16"

    def shape(self, n, local=False):
        width, *tail = self.dims
        return [n, width // 2 if local and self.layout == "split" else width, *tail]


def fields(sp, *, residual_f32=True):
    yield Field("embed", (H,), widened=residual_f32)
    for i in range(LAYERS):
        prefix = f"layer.{i:02d}."

        def layer(name, dims=(H,), layout="replica", acc="", pointwise=(), prefix=prefix):
            widened = residual_f32 and name in {"attn", "ffn", "out"}
            return Field(
                prefix + name,
                dims,
                layout,
                prefix + acc if acc else "",
                tuple(prefix + operand for operand in pointwise),
                widened,
            )

        yield layer("pre")
        for name, dims in (("q", Q), ("k", KV), ("v", KV), ("gate", Q)):
            yield layer(name + "_raw", dims, "split", "acc_" + name)
        yield layer("q", Q, "split")
        yield layer("k", KV, "split")
        yield layer("v", KV, "split", pointwise=("v_raw",))
        yield layer("context", Q, "split")
        yield layer("gated", (math.prod(Q),), "split", pointwise=("context", "gate_raw"))
        yield layer("o_raw", layout="sum", acc="acc_o")
        yield layer("attn")
        yield layer("mlp_pre")
        yield layer("gate", (FFN,), "split", "acc_mlp_gate")
        yield layer("up", (FFN,), "split", "acc_up")
        yield layer("down_in", (FFN,), "split", pointwise=("gate", "up"))
        yield layer("down_raw", layout="sum", acc="acc_down")
        yield layer("ffn")
        yield layer("out", pointwise=() if sp and i else ("ffn",))
    yield Field("final", (H,))
    yield Field("raw_logits", (VOCAB,), "split", "acc_logits")
    yield Field("logits", (VOCAB,), "split", pointwise=("raw_logits",), widened=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = {}
    for k, v in pairs:
        require(k not in obj, f"Duplicate manifest key {k}")
        obj[k] = v
    return obj


def read_manifest(root):
    m = json.loads((root / "manifest.json").read_bytes(), object_pairs_hook=unique)
    require(isinstance(m, dict) and isinstance(m.get("shapes"), dict), f"Invalid manifest in {root}")
    ids = m.get("input_ids")
    require(
        isinstance(ids, list)
        and 0 < len(ids) <= 12288
        and all(type(i) is int and 0 <= i < VOCAB for i in ids),
        f"Invalid input_ids in {root}",
    )
    sp = m.get("sp")
    require(type(sp) in (float, int) and 0 <= sp <= 2, f"Invalid SP strength in {root}")
    return m


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_media_rows(ids, embedding, manifest, tokens=None):
    """Check the exact bytes injected into each modality's positions, in prompt order."""
    tokens = MEDIA if tokens is None else tokens
    ids = np.asarray(ids)
    for kind, token in tokens.items():
        selected = ids == token
        if selected.any():
            rows = embedding[selected]
            data = bf16_bytes(rows, kind) if rows.dtype.itemsize == 4 else rows
            require(
                sha(data) == manifest.get("sha256_" + kind),
                f"Wrong {kind} embedding rows or placeholder order",
            )
        else:
            require("sha256_" + kind not in manifest, f"Unexpected {kind} features without placeholders")


def read_tensor(root, shapes, key, shape):
    """Expand BF16 exactly. FP32 is left untouched, including all low bits."""
    path = root / key
    require(shapes.get(key) == shape, f"{path} must have shape {shape}, got {shapes.get(key)}")
    width = 2 if key.endswith(".bf16") else 4
    require(path.stat().st_size == math.prod(shape) * width, f"Wrong byte count for {path}")
    x = np.memmap(path, mode="r", dtype="<u2" if width == 2 else "<u4", shape=tuple(shape))
    bits = x.astype("<u4") << 16 if width == 2 else x
    require(np.isfinite(bits.view("<f4")).all(), f"Non-finite value in {path}")
    return bits


def cast_bf16(bits):
    """RN-even only for declared internal casts after FP32 GEMM / TP reduction."""
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    require(np.isfinite(rounded.view("<f4")).all(), "Non-finite BF16 cast")
    return rounded


def bf16_bytes(bits, name):
    require(not (bits & 0xFFFF).any(), f"{name} has FP32 values not representable as BF16")
    return (bits >> 16).astype("<u2").tobytes()


def first_error(mask, expected, actual):
    idx = np.unravel_index(mask.argmax(), mask.shape)
    return {
        "index": [int(x) for x in idx],
        "expected": float(expected.view("<f4")[idx]),
        "actual": float(actual.view("<f4")[idx]),
        "expected_bits": f"{expected[idx]:08x}",
        "actual_bits": f"{actual[idx]:08x}",
    }


class Engine:
    def __init__(self, root):
        self.root = root
        m = read_manifest(root)
        require(m.get("format") in (1, 2), f"Unsupported CUDA trace format in {root}")
        self.ids, self.sp, self.shapes = m["input_ids"], m["sp"], m["shapes"]
        self.n = len(self.ids)
        self.rows = m.get("logits_rows", self.n)
        require(
            type(self.rows) is int and (self.rows == self.n if self.n <= 128 else 1 <= self.rows <= 128),
            "Invalid number of requested logits rows",
        )
        # Format 2 stores target residuals as BF16. Logits and GEMM
        # accumulators keep the existing FP32 representation in both formats.
        self.fields = list(fields(self.sp, residual_f32=m["format"] == 1))
        self.info = {
            "sha256_prompt": sha(np.array(self.ids, dtype="<i4").tobytes()),
            "sp": self.sp,
            "tokens": self.n,
            "raw": m["raw"],
            "mode": m["mode"],
            "logits_rows": self.rows,
            "first_logit_position": self.n - self.rows,
        }
        expected = {f"rank{r}/{f.source}" for f in self.fields for r in range(2)}
        self.media = []
        for kind, token in MEDIA.items():
            key = kind + ".bf16"
            rows = self.ids.count(token)
            if rows:
                self.media.append(kind)
                values = read_tensor(root, self.shapes, key, [rows, H])
                self.info["sha256_" + kind] = sha(bf16_bytes(values, key))
                expected.add(key)
            else:
                require(not (root / key).exists(), f"Unexpected {key} without placeholders")
        if self.sp:
            a, b = self.ranks("directions.f32", [LAYERS - 1, H])
            require(np.array_equal(a, b), "SP direction buffers differ between ranks")
            self.info["sha256_directions"] = sha(a)
            expected.update({"rank0/directions.f32", "rank1/directions.f32"})
        require(
            set(self.shapes) == expected,
            f"Unexpected CUDA tensor set: {sorted(expected ^ set(self.shapes))[:3]}",
        )

    def ranks(self, name, shape):
        return [read_tensor(self.root, self.shapes, f"rank{r}/{name}", shape) for r in range(2)]

    def length(self, f):
        return self.rows if f.name in {"final", "raw_logits", "logits"} else self.n

    def load(self, f):
        a, b = self.ranks(f.source, f.shape(self.length(f), local=True))
        if f.name == "embed" and self.media:
            for replica in (a, b):
                check_media_rows(self.ids, replica, self.info)
        info = {"source": f.source, "layout": f.layout, "derived": bool(f.accumulator)}
        if f.layout == "replica":
            mismatch = a != b
            if mismatch.any():
                info["replica_mismatch"] = dict(count=int(mismatch.sum()), **first_error(mismatch, a, b))
            bits = a
        elif f.layout == "sum":
            bits = np.add(a.view("<f4"), b.view("<f4"), dtype="<f4").view("<u4")
            require(np.isfinite(bits.view("<f4")).all(), f"Non-finite sum in {f.name}")
        else:
            bits = np.concatenate((a, b), axis=1)
        if f.source.endswith(".f32"):
            info["nonzero_low16"] = int(np.count_nonzero(bits & 0xFFFF))
        if f.accumulator:
            bits = cast_bf16(bits)
        return bits, info


def merge(engine, out):
    """Write the replay inputs without rounding any observed tensor."""
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    m = dict(engine.info, input_ids=engine.ids, shapes={}, derived={}, sha256_tensors={})
    for kind in engine.media:
        key = kind + ".bf16"
        data = (engine.root / key).read_bytes()
        digest = engine.info["sha256_" + kind]
        require(sha(data) == digest, f"{kind} changed during merge")
        (out / key).write_bytes(data)
        m["shapes"][key] = engine.shapes[key]
        m["sha256_tensors"][key] = digest
    for f in engine.fields:
        bits, info = engine.load(f)
        require("replica_mismatch" not in info, f"Replica mismatch at {f.name}")
        data = bf16_bytes(bits, f.name)
        (out / f.native).write_bytes(data)
        m["sha256_tensors"][f.native] = sha(data)
        m["shapes"][f.native] = list(bits.shape)
        if f.accumulator:
            m["derived"][f.native] = info
    (out / "manifest.json").write_text(json.dumps(m, indent=2, allow_nan=False) + "\n")
    return {"status": "merged", "tensors": len(m["shapes"]), "derived": len(m["derived"]), **engine.info}


def pair_native(engine, root, replay):
    m = read_manifest(root)
    require(
        m["input_ids"] == engine.ids and m.get("sha256_prompt") == engine.info["sha256_prompt"],
        f"Prompt mismatch in {root}",
    )
    require(np.float32(m["sp"]) == np.float32(engine.sp), f"SP strength mismatch in {root}")
    require(
        m.get("implementation") == "eager"
        and m.get("transformers") == "5.19.0"
        and m.get("sha256_modeling") == MODELING_SHA256,
        f"Unexpected native implementation in {root}",
    )
    lengths = m.get("packed_lengths")
    require(
        isinstance(lengths, list)
        and engine.n in lengths
        and all(type(n) is int and n > 0 for n in lengths),
        f"Invalid position reset lengths in {root}",
    )
    require(
        m.get("float32_matmul_precision", "highest") == "highest"
        and not m.get("allow_bf16_reduced_precision_reduction"),
        f"Unexpected matmul precision in {root}",
    )
    require(m.get("sha256_directions") == engine.info.get("sha256_directions"), "Different SP directions")
    layer = m.get("layer")
    if layer is None or "video" in engine.media or any("sha256_" + kind in m for kind in MEDIA):
        require(
            all(m.get("sha256_" + kind) == engine.info.get("sha256_" + kind) for kind in MEDIA),
            "Different visual inputs",
        )
    if layer is None:
        require(m.get("logits_rows", engine.n) == engine.rows, "Different final/logit positions")
        selected = engine.fields
        sources = {"embed.bf16", *(f"layer.{i:02d}.out.bf16" for i in range(LAYERS))}
    else:
        require(replay and type(layer) is int and 0 <= layer < LAYERS, "Invalid single layer replay")
        selected = [f for f in engine.fields if f.name.startswith(f"layer.{layer:02d}.")]
        sources = {"embed.bf16" if not layer else f"layer.{layer - 1:02d}.out.bf16"}
    names = {f.native for f in selected}
    require(
        names == set(m["shapes"]), f"Unexpected native tensor set: {sorted(names ^ set(m['shapes']))[:3]}"
    )
    if "sha256_tensors" in m:
        require(set(m["sha256_tensors"]) == names, "Incomplete native tensor digests")
    if replay:
        hashes = m.get("replay_sha256")
        require(isinstance(hashes, dict) and set(hashes) == sources, "Incomplete replay input hashes")
        for f in engine.fields:
            if f.native in sources:
                bits, info = engine.load(f)
                require(
                    "replica_mismatch" not in info and sha(bf16_bytes(bits, f.name)) == hashes[f.native],
                    f"Replay did not consume this engine's {f.native}",
                )
    else:
        require(m.get("replay_sha256") is None, "A replay cannot serve as the baseline")
    return m, selected


def error_summary(expected, actual, mismatch):
    # Use double precision for reporting only. The equality decision uses all bits.
    count = int(np.count_nonzero(mismatch))
    result = {"elements": actual.size, "mismatches": count, "max_abs": 0.0, "rmse": 0.0}
    if count:
        delta = np.subtract(actual.view("<f4"), expected.view("<f4"), dtype=np.float64)
        np.abs(delta, out=delta)
        result.update(first=first_error(mismatch, expected, actual), max_abs=float(delta.max()))
        np.square(delta, out=delta)
        result["rmse"] = math.sqrt(float(delta.mean()))
    return result


def describe(engine, f, first, comparison):
    position, channel = first["index"][:2]
    detail = dict(
        name=f.name,
        derived=bool(f.accumulator),
        source=f.source,
        **first,
        position=position + engine.n - engine.length(f),
        comparison=comparison,
    )
    if f.layout == "split":
        detail["rank"] = int(channel >= f.dims[0] // 2)
    return detail


def compare_pair(engine, root, replay=False):
    m, selected = pair_native(engine, root, replay)
    needed = {operand for f in selected for operand in f.pointwise}
    equal = {}
    report = {
        "status": "exact",
        "layer": m.get("layer"),
        "tensors": {},
        "first_divergence": None,
        "first_observed_divergence": None,
        "first_pointwise_divergence": None,
        "mismatches": 0,
        "observed_mismatches": 0,
        "replica_mismatches": 0,
        "pointwise_mismatches": 0,
        "provenance": {
            k: m[k]
            for k in (
                "torch",
                "transformers",
                "device",
                "sha256_modeling",
                "sha256_config",
                "sha256_index",
                "packed_lengths",
            )
        },
    }
    for f in selected:
        expected = read_tensor(root, m["shapes"], f.native, f.shape(engine.length(f)))
        if "sha256_tensors" in m:
            require(
                sha(bf16_bytes(expected, f.name)) == m["sha256_tensors"][f.native],
                f"Wrong native tensor digest at {f.name}",
            )
        if f.name == "embed" and engine.media:
            check_media_rows(engine.ids, expected, engine.info)
        actual, info = engine.load(f)
        mismatch = actual != expected
        info.update(error_summary(expected, actual, mismatch))
        report["tensors"][f.name] = info
        if f.name in needed:
            equal[f.name] = ~mismatch.ravel()
        if f.pointwise:
            # Check elementwise operators even when some OTHER rows or
            # channels already diverged in an upstream reduction.
            same_input = equal.pop(f.pointwise[0])
            for key in f.pointwise[1:]:
                same_input &= equal.pop(key)
            unexplained = same_input.reshape(actual.shape) & mismatch
            count = int(np.count_nonzero(unexplained))
            info["pointwise"] = {
                "operands": f.pointwise,
                "equal_inputs": int(same_input.sum()),
                "mismatches": count,
            }
            report["pointwise_mismatches"] += count
            if count:
                detail = first_error(unexplained, expected, actual)
                info["pointwise"]["first"] = detail
                if report["first_pointwise_divergence"] is None:
                    report["first_pointwise_divergence"] = describe(engine, f, detail, "native")
        report["mismatches"] += info["mismatches"]
        if not f.accumulator:
            report["observed_mismatches"] += info["mismatches"]
        replica = info.get("replica_mismatch", {})
        report["replica_mismatches"] += replica.get("count", 0)
        if info["mismatches"] or replica:
            report["status"] = "different"
            first = info["first"] if info["mismatches"] else replica
            detail = describe(engine, f, first, "native" if info["mismatches"] else "rank0_vs_rank1")
            if report["first_divergence"] is None:
                report["first_divergence"] = detail
            if not f.accumulator and report["first_observed_divergence"] is None:
                report["first_observed_divergence"] = detail
    return report


def compare(engine, baseline, replay=None):
    native = compare_pair(engine, baseline)
    result = dict(status=native["status"], **engine.info, native=native)
    if replay is not None:
        local = compare_pair(engine, replay, replay=True)
        for key in ("sha256_modeling", "sha256_config", "sha256_index"):
            require(native["provenance"][key] == local["provenance"][key], f"Replay {key} differs")
        result["replay"] = local
        if local["status"] != "exact":
            result["status"] = "different"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("compare", help="compare a native case and both CUDA ranks")
    run.add_argument("native", type=Path)
    run.add_argument("cuda", type=Path)
    run.add_argument("--replay", type=Path, help="native replay on these exact CUDA layer inputs")
    export = commands.add_parser("merge", help="export one CUDA case in replay format")
    export.add_argument("cuda", type=Path)
    export.add_argument("out", type=Path, help="new replay input directory, ending in the prompt stem")
    args = parser.parse_args(argv)
    try:
        engine = Engine(args.cuda)
        report = (
            merge(engine, args.out)
            if args.command == "merge"
            else compare(engine, args.native, args.replay)
        )
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as e:
        print(json.dumps({"status": "invalid", "error": str(e)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, allow_nan=False, ensure_ascii=False))
    return 1 if report["status"] == "different" else 0


if __name__ == "__main__":
    raise SystemExit(main())
