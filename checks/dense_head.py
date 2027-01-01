"""Replay every vocabulary row from the last layer of a verify_native.sh capture."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transformers
from safetensors import safe_open

from . import audit
from . import compare_traces as traces
from . import native_text as native
from . import native_vision_blas as blas
from . import reduce_linear as linear
from .compare_traces import VOCAB, H, require, sha
from .native_text import BF16, muse
from .native_text_coverage import tensor
from .native_text_tree import tree_mean
from .native_vision import CHECKPOINT_HASHES, digest

STATE = f"layer.{traces.LAYERS - 1:02d}.out"
RANKS = (torch.device("cuda:0"), torch.device("cuda:1"))
DEVICE = RANKS[0]


@dataclass
class Capture:
    ids: list[int]
    native: dict[str, torch.Tensor]
    worker: dict[str, torch.Tensor]
    accumulators: torch.Tensor
    info: dict


def capture(root):
    """Recheck the backbone first, then bind the replay to both physical ranks."""
    raw, merged = root / "ranks/0", root / "merged"
    engine = traces.Engine(raw)
    require(128 < engine.n <= 4096, "Expected a 129–4096 position trace")
    require(traces.read_manifest(raw)["format"] == 2, "Need physical BF16 residuals")
    require(engine.info["raw"] == 0 and engine.info["mode"] == 1, "Expected packed weights")
    verdict = audit.native(root)
    coverage = audit.read(root / "coverage.json")
    (manifest,) = (root / "native").glob("*/manifest.json")
    source, _ = traces.pair_native(engine, manifest.parent, False)
    joined = traces.read_manifest(merged)
    require(source["torch"] == str(torch.__version__), "PyTorch release differs from capture")
    require(
        source["sha256_config"] == CHECKPOINT_HASHES["config.json"]
        and source["sha256_index"] == CHECKPOINT_HASHES["model.safetensors.index.json"],
        "Wrong Coder393 config or weight index",
    )
    fields = {field.name: field for field in engine.fields}
    reference, worker, rank_hashes = {}, {}, {}
    for key in (STATE, *native.FINAL_KEYS):
        field = fields[key]
        shape = field.shape(engine.length(field))
        original, _ = tensor(manifest.parent, source, key, shape)
        rank_hashes[key] = [digest(raw / f"rank{i}" / field.source) for i in range(2)]
        value, _ = tensor(merged, joined, key, shape)
        bits, meta = engine.load(field)
        require("replica_mismatch" not in meta, f"Rank mismatch at {key}")
        require(traces.bf16_bytes(bits, key) == value.tobytes(), f"Raw and merged differ at {key}")
        reference[key] = torch.from_numpy(original.copy()).view(BF16)
        worker[key] = torch.from_numpy(value.copy()).view(BF16)
    partials = engine.ranks(fields["raw_logits"].source, [engine.rows, VOCAB // 2])
    acc = torch.from_numpy(np.concatenate(partials, axis=1).view("<f4"))
    return Capture(
        engine.ids,
        reference,
        worker,
        acc,
        {
            "coverage_sha256": digest(root / "coverage.json"),
            "rank_sha256": rank_hashes,
            "native_input_sha256": source["sha256_tensors"][fields[STATE].native],
            "native_manifest": coverage["sha256"]["native_manifest"],
            "merged_manifest": coverage["sha256"]["merged_manifest"],
            "sha256_prompt": engine.info["sha256_prompt"],
            "sp": engine.sp,
            "anchor": verdict["logits"]["different"],
            "libraries": coverage["linear_evidence"]["dynamic_libraries"],
        },
    )


def weight_span(line, file, key, shape):
    """Compare the byte range Rank::load reads with the named safetensors entry."""
    path, offset, rows, columns = line.split()
    require(Path(path).samefile(file), f"Wrong shard for {key}")
    with file.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        item = json.loads(stream.read(size), object_pairs_hook=traces.unique)[key]
    lo, hi = item["data_offsets"]
    require(
        item["dtype"] == "BF16"
        and tuple(item["shape"]) == shape
        and (int(rows), int(columns)) == (int(np.prod(shape)) // H, H)
        and int(offset) == 8 + size + lo
        and hi - lo == 2 * int(np.prod(shape)),
        f"Wrong CUDA weight layout for {key}",
    )


def native_head(root):
    """Materialize only the two parameters exercised after the recorded boundary."""
    require(sys.byteorder == "little", "Need native little-endian captures")
    require(
        transformers.__version__ == "5.19.0" and digest(Path(muse.__file__)) == native.MODELING_SHA256,
        "Wrong Transformers implementation",
    )
    sums = root / "SHA256SUMS"
    require(digest(sums) == audit.MANIFEST, "Wrong BF16 release")
    hashes = {name: h for h, name in map(str.split, sums.read_text().splitlines())}
    for name in ("config.json", "model.safetensors.index.json"):
        require(digest(root / name) == hashes[name] == CHECKPOINT_HASHES[name], "Wrong release metadata")
    index = audit.read(root / "model.safetensors.index.json")["weight_map"]
    table = Path("model.idx").read_text().splitlines()
    require(len(table) == 627, "Wrong CUDA weight table length")
    config = native.MuseGlimmerConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = muse.MuseGlimmerForConditionalGeneration(config).eval()
    params = (
        (1, "model.language_model.norm.weight", (H,), model.model.language_model.norm),
        (626, "lm_head.weight", (VOCAB, H), model.lm_head),
    )
    for name in {index[key] for _, key, _, _ in params}:
        require(digest(root / name) == hashes[name], "Head shard differs from BF16 release")
    fingerprints = {}
    for pos, key, shape, module in params:
        file = root / index[key]
        weight_span(table[pos], file, key, shape)
        with safe_open(file, framework="pt", device="cpu") as src:
            w = src.get_tensor(key)
            require(w.dtype == BF16 and w.is_contiguous() and torch.isfinite(w).all(), f"Invalid {key}")
            fingerprints[key] = sha(linear.cpu_bits(w))
            module.load_state_dict({"weight": w.to(DEVICE)}, strict=True, assign=True)
    return model, fingerprints


def project(model, normalized, inject=None):
    """Execute the official LM head and softcap, or just the softcap after a known BF16 cut."""
    value = muse.MuseGlimmerModelOutputWithPast(last_hidden_state=normalized[None])
    with patch.object(model.model, "forward", return_value=value):
        if inject is not None:
            with patch.object(model.lm_head, "forward", return_value=inject[None]):
                return model(use_cache=False, return_dict=True).logits[0]
        raw = []
        handle = model.lm_head.register_forward_hook(lambda _m, _args, y: raw.append(y[0]))
        try:
            scores = model(use_cache=False, return_dict=True).logits[0]
        finally:
            handle.remove()
    (logits,) = raw
    require(
        logits.dtype == scores.dtype == BF16
        and logits.shape == scores.shape == (len(normalized), VOCAB)
        and torch.isfinite(logits).all()
        and torch.isfinite(scores).all(),
        "Unexpected native head result",
    )
    return logits, scores


class Worker:
    """One process, one load of the two CUDA rank heads."""

    def __init__(self, lib):
        self.lib = ct.CDLL(str(lib.resolve()))
        self.lib.dense_open.argtypes = []
        self.lib.dense_open.restype = None
        self.lib.dense_last.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
        self.lib.dense_last.restype = None
        self.lib.dense_open()

    def last(self, rank, state, start, end):
        rows = end - start
        require(
            0 <= start < end <= len(state)
            and state.shape[1:] == (H,)
            and state.dtype == BF16
            and state.is_contiguous()
            and state.device == torch.device("cuda", rank),
            "Invalid dense head input",
        )
        final = torch.empty((rows, H), dtype=BF16, device=state.device)
        acc = torch.empty((rows, VOCAB // 2), dtype=torch.float32, device=state.device)
        scores = torch.empty_like(acc)
        torch.cuda.synchronize(rank)
        self.lib.dense_last(rank, end, rows, *(x.data_ptr() for x in (state, final, acc, scores)))
        return tuple(x.to(DEVICE) for x in (final, acc, scores))


def sections(n, tail):
    """Match the archived tail shape exactly. Avoid a second narrow GEMM where possible."""
    require(
        type(n) is int and type(tail) is int and 128 < n <= 4096 and 1 <= tail <= 128,
        "Invalid dense trace shape",
    )
    start = 0
    while start < n - tail:
        left = n - tail - start
        width = left if left <= 128 else min(128, left - 17)
        yield start, start + width
        start += width
    yield start, n


def bits(x):
    require(x.dtype in (BF16, torch.float32), "Wrong precision")
    return x.view(torch.int16 if x.dtype == BF16 else torch.int32)


def expect(x, y, label):
    require(x.shape == y.shape and x.dtype == y.dtype and torch.equal(bits(x), bits(y)), label)


def diagnostics(first, labels, full, tiled, scores, local, norm, head):
    """Compare all vocabulary items. Next-token labels include media placeholders."""
    a, b = full.float(), scores.float()
    x, y = a.max(1), b.max(1)

    def count(u, v):
        return (bits(u) != bits(v)).sum(1).tolist()

    def nll(z):
        data = z[: len(labels)].double()
        values = torch.logsumexp(data, 1) - data.gather(1, labels[:, None])[:, 0]
        return values.tolist() + [None] * (len(full) - len(labels))

    fields = {
        "logit_bits": count(full, scores),
        "regrouped_logit_bits": count(tiled, scores),
        "regrouping_alone": count(full, tiled),
        "same_operand_norm_bits": count(*norm),
        "same_operand_head_bits": count(*head),
        "softcap_input_effect": count(local, scores),
        "top_changed": (x.indices != y.indices).tolist(),
        "native_ties": (a == x.values[:, None]).sum(1).tolist(),
        "engine_ties": (b == y.values[:, None]).sum(1).tolist(),
        "max_abs": (a - b).abs().amax(1).tolist(),
        "nll_native": nll(full),
        "nll_engine": nll(scores),
    }
    return [dict(position=first + j, **{k: v[j] for k, v in fields.items()}) for j in range(len(full))]


@torch.inference_mode()
def compare(case, model, worker, api):
    n, tail = len(case.ids), len(case.native["logits"])
    norm = model.model.language_model.norm
    w = model.lm_head.weight
    halves = w.chunk(2)
    native_norm = norm(case.native[STATE].to(DEVICE)[None])[0]
    expect(native_norm[-tail:], case.native["final"].to(DEVICE), "Native tail norm")
    full = project(model, native_norm)[1]
    states = [case.worker[STATE].to(device) for device in RANKS]
    for state in states:
        expect(state.cpu(), case.worker[STATE], "Worker state transfer")
    same_norm = norm(states[0][None])[0]
    with patch.object(torch.Tensor, "mean", tree_mean):
        tree = norm(states[0][None])[0]
    same_raw, local = project(model, tree)
    # The calibrated controls prescribe a full matrix for the vocabulary projection.
    expect(api(tree, w, bf16_out=True), same_raw, "Full native BF16 projection")
    expect(api(tree, w).to(BF16), same_raw, "Full FP32 head control")
    labels = torch.tensor(case.ids, dtype=torch.long, device=DEVICE)
    records, widths, checked = [], [], 0
    hashes = {
        name: hashlib.sha256()
        for name in (
            "official_full_logits",
            "official_tiled_logits",
            "engine_logits",
            "engine_accumulators",
            "engine_final",
            "native_on_engine_final",
        )
    }
    for start, end in sections(n, tail):
        width = end - start
        widths.append(width)
        part = slice(start, end)
        x = tree[part]
        native_raw, tiled = project(model, native_norm[part])
        partials, values = [], []
        for rank, state in enumerate(states):
            final, acc, y = worker.last(rank, state, start, end)
            expect(final, x, "Worker RMS reduction")
            expect(api(x, halves[rank], parts=4, tree=width <= 16), acc, "Rank FP32 accumulator")
            require(torch.isfinite(acc).all() and torch.isfinite(y).all(), "Non-finite rank result")
            partials.append(acc)
            values.append(y)
        joint = torch.cat(partials, 1)
        y = torch.cat(values, 1)
        raw, scores = joint.to(BF16), y.to(BF16)
        require(torch.isfinite(raw).all(), "Non-finite BF16 projection")
        expect(scores.float(), y, "Logits did not preserve BF16")
        expect(project(model, x, raw), scores, "Native pointwise softcap")
        if end == n:
            expect(native_raw, case.native["raw_logits"].to(DEVICE), "Native raw tail")
            expect(tiled, case.native["logits"].to(DEVICE), "Native logit tail")
            expect(x, case.worker["final"].to(DEVICE), "Worker norm tail")
            expect(joint, case.accumulators.to(DEVICE), "Worker FP32 tail")
            expect(raw, case.worker["raw_logits"].to(DEVICE), "Worker raw tail")
            expect(scores, case.worker["logits"].to(DEVICE), "Worker logit tail")
        changed = bits(same_raw[part]) != bits(raw)
        require(
            not ((bits(local[part]) != bits(scores)) & ~changed).any(), "Softcap changed identical inputs"
        )
        mask = changed.cpu().numpy()
        if mask.any():
            checked += linear.products(x, w, [x, x], halves, False, mask)
        for h, array in zip(
            hashes.values(), (full[part], tiled, scores, joint, x, same_raw[part]), strict=True
        ):
            h.update(linear.cpu_bits(array))
        records.extend(
            diagnostics(
                start,
                labels[start + 1 : end + 1],
                full[part],
                tiled,
                scores,
                local[part],
                (same_norm[part], x),
                (same_raw[part], raw),
            )
        )
    require(len(records) == n and sum(widths) == n, "Incomplete head replay")
    counts = {
        k: sum(row[k] for row in records)
        for k in (
            "logit_bits",
            "regrouped_logit_bits",
            "regrouping_alone",
            "same_operand_norm_bits",
            "same_operand_head_bits",
            "softcap_input_effect",
            "top_changed",
        )
    }
    require(checked == counts["same_operand_head_bits"] * H, "Incomplete product coverage")
    require(sum(r["regrouped_logit_bits"] for r in records[-tail:]) == case.info["anchor"], "Tail changed")
    averages = {k: sum(row["nll_" + k] for row in records[:-1]) / (n - 1) for k in ("engine", "native")}
    return dict(
        **case.info,
        positions=n,
        logits=n * VOCAB,
        additional_positions=n - tail,
        additional_logits=(n - tail) * VOCAB,
        anchor_rows=tail,
        anchor_exact=True,
        tile_rows=widths,
        hashes={k: h.hexdigest() for k, h in hashes.items()},
        counts=counts,
        labels=n - 1,
        changed_positions=sum(bool(r["logit_bits"]) for r in records),
        max_abs=max(r["max_abs"] for r in records),
        diagnostic_native_nll=averages["native"],
        diagnostic_engine_nll=averages["engine"],
        diagnostic_delta_nll=averages["engine"] - averages["native"],
        equal_operand_replay={
            "norm_elements": n * H,
            "fp32_accumulators": n * VOCAB,
            "checked_products": checked,
            "softcap_elements": n * VOCAB,
            "unexplained": 0,
        },
        rows=records,
    )


def select_blas():
    """Resolve the same shared objects as PyTorch, before opening the CUDA adapters."""
    wheel = distribution("nvidia-cublas")
    require(wheel.version == blas.BLAS_VERSION, "Wrong cuBLAS wheel")
    lib = wheel.locate_file("nvidia/cu13/lib").resolve()
    for name in ("libcublas.so.13", "libcublasLt.so.13"):
        require(
            digest(lib / name) == digest(Path("build/blas") / name), f"Build differs from wheel: {name}"
        )
    old = os.environ.get("LD_LIBRARY_PATH", "")
    if old.split(os.pathsep)[0] != str(lib):
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), old]))
        os.execv(sys.executable, sys.orig_argv)


def run(root):
    require(torch.__version__ == "2.16.0+cu132", "Expected PyTorch 2.16.0+cu132")
    require(torch.cuda.device_count() == 2, "Need two CUDA GPUs")
    require(all(torch.cuda.get_device_capability(i) == (8, 9) for i in range(2)), "Expected SM89")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    case = capture(root)
    model, weights = native_head(native.MODEL)
    with tempfile.TemporaryDirectory(dir="build") as directory:
        base = Path(directory)
        control, adapter = base / "control.so", base / "head.so"
        linear.build(control, dynamic=True)
        src = Path(__file__).with_suffix(".cu")
        subprocess.run(
            [
                os.environ.get("NVCC", "nvcc"),
                "-O3",
                "-std=c++17",
                "-arch=sm_89",
                "-allow-unsupported-compiler",
                "--expt-relaxed-constexpr",
                "-Xcompiler=-pthread",
                "-Xcompiler=-fPIC",
                "--shared",
                "-Icuda",
                src,
                "-lcublas",
                "-lcublasLt",
                "-o",
                adapter,
            ],
            check=True,
        )
        worker = Worker(adapter)
        with closing(linear.Gemm(control, dynamic=True)) as api:
            libs = blas.libraries()
            blas.require_native_blas(libs)
            current = {name: row["sha256"] for name, row in libs["loaded"].items()}
            require(
                current == case.info["libraries"] == {k: v["sha256"] for k, v in api.libraries.items()}
                and api.version == 130403,
                "cuBLAS provider mismatch",
            )
            result = compare(case, model, worker, api)
        files = [
            src,
            Path(__file__),
            adapter,
            control,
            Path("checks/check_linear.cu"),
            Path(linear.__file__),
            Path(native.__file__),
            Path("checks/native_text_tree.py"),
            Path("cuda/engine.cu"),
            *sorted(Path("cuda").glob("*.cuh")),
        ]
        return dict(
            kind="dense_head",
            passed=True,
            **result,
            weights=weights,
            model_manifest=audit.MANIFEST,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            hf_modeling=native.MODELING_SHA256,
            files={p.name: digest(p) for p in files},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="an existing scripts/verify_native.sh report directory")
    args = parser.parse_args()
    select_blas()
    print(json.dumps(run(args.folder), allow_nan=False))
