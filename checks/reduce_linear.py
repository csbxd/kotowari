"""Recompute both rank accumulators and native BF16 linears on the same operands.

python -m checks.reduce_linear validation/cuda/0 validation/merged/code validation/isolated.json
python -m checks.reduce_linear --compile-only build/check_linear.so

The witness covers linear layers only. Equality is bitwise, including signed
zeros. No recorded output is used to calculate a candidate projection.
"""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch
from safetensors import safe_open

from checks import compare_traces as traces
from checks import linear_schedule
from checks.compare_traces import require, sha
from checks.paths import MODEL

BF = torch.bfloat16
H, D, Q, KV, FF, V, LAYERS = 6656, 128, 32, 2, 19968, 202048, 52


@dataclass(frozen=True)
class Projection:
    key: str
    weight: str
    accumulator: str
    dims: tuple

    @property
    def n(self):
        return math.prod(self.dims)


@dataclass(frozen=True)
class Group:
    source: str
    k: int
    outputs: tuple
    split_k: bool = False
    parts: int = 1

    def stripe(self, t, tile, up_rows):
        if self.split_k and tile and t >= 2 * tile:
            return tile
        if self.source.endswith(".mlp_pre") and up_rows and t > up_rows:
            return up_rows
        return 0


def groups():
    """Logical HF axes and the corresponding physical accumulator order."""
    for i in range(LAYERS):
        prefix = f"layer.{i:02d}."
        module = f"model.language_model.layers.{i}."

        def projection(name, path, acc, *dims, prefix=prefix, module=module):
            return Projection(
                prefix + name,
                module + path + "_proj.weight",
                prefix + "acc_" + acc,
                dims,
            )

        yield Group(
            prefix + "pre",
            H,
            (
                projection("q_raw", "self_attn.q", "q", Q, D),
                projection("k_raw", "self_attn.k", "k", KV, D),
                projection("v_raw", "self_attn.v", "v", KV, D),
                projection("gate_raw", "self_attn.gate", "gate", Q, D),
            ),
        )
        yield Group(prefix + "gated", Q * D, (projection("o_raw", "self_attn.o", "o", H),), True)
        yield Group(
            prefix + "mlp_pre",
            H,
            (
                projection("gate", "mlp.gate", "mlp_gate", FF),
                projection("up", "mlp.up", "up", FF),
            ),
        )
        yield Group(
            prefix + "down_in",
            FF,
            (projection("down_raw", "mlp.down", "down", H),),
            True,
        )
    yield Group(
        "final",
        H,
        (Projection("raw_logits", "lm_head.weight", "acc_logits", (V,)),),
        parts=4,
    )


def build(path, dynamic=False):
    # PyTorch and the engine may use different cuBLAS releases with the same
    # SONAME. Static mode isolates the toolkit version. Dynamic mode uses the
    # same two shared libraries as a worker launched with LD_LIBRARY_PATH.
    libs = ["-lcublas"] if dynamic else ["-lcublas_static", "-lcublasLt_static", "-lculibos"]
    subprocess.run(
        [
            os.environ.get("NVCC", "nvcc"),
            "-std=c++17",
            "-arch=sm_89",
            "-allow-unsupported-compiler",
            "-O3",
            "-shared",
            "-Xcompiler=-fPIC",
            "-Xlinker=--exclude-libs=ALL",
            str(Path(__file__).with_name("check_linear.cu")),
            *libs,
            "-o",
            str(path),
        ],
        check=True,
    )


def blas_libraries(lib, dynamic):
    """Identify the actual providers of the symbols after PyTorch has loaded."""
    require(hasattr(lib, "cublasGemmEx") == dynamic, "Helper linkage does not match --dynamic")
    if not dynamic:
        return {}

    class Info(ct.Structure):
        _fields_ = [
            ("path", ct.c_char_p),
            ("base", ct.c_void_p),
            ("name", ct.c_char_p),
            ("addr", ct.c_void_p),
        ]

    paths = [Path(p) for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    libraries = {}
    for name, symbol in (("libcublas.so.13", "cublasGemmEx"), ("libcublasLt.so.13", "cublasLtCreate")):
        info = Info()
        address = ct.cast(getattr(lib, symbol), ct.c_void_p)
        require(ct.CDLL(None).dladdr(address, ct.byref(info)) != 0, f"Cannot resolve {symbol}")
        loaded = Path(os.fsdecode(info.path)).resolve()
        expected = next((p / name for p in paths if (p / name).is_file()), None)
        if expected:
            require(loaded.samefile(expected), f"Loaded {loaded}, LD_LIBRARY_PATH selects {expected}")
        with loaded.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        libraries[name] = {"path": str(loaded), "sha256": digest}
    return libraries


class Gemm:
    def __init__(self, path, dynamic=False):
        self.lib = ct.CDLL(str(path.resolve()))
        require(
            hasattr(self.lib, "check_linear_v2") and hasattr(self.lib, "check_workspace"),
            "Rebuild check_linear with BF16 output and workspace support",
        )
        self.libraries = blas_libraries(self.lib, dynamic)
        self.calibrated = None
        self.handle, version = ct.c_void_p(), ct.c_int()
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.lib.check_open(ct.byref(self.handle), stream, ct.byref(version))
        require(rc == 0, f"cuBLAS initialization failed with status {rc}")
        self.version = version.value
        # PyTorch supplies its own workspace. Its size affects cuBLAS kernel
        # selection. Keep the original handle untouched for the engine path.
        self.eager = ct.c_void_p()
        rc = self.lib.check_open(ct.byref(self.eager), stream, ct.byref(version))
        require(rc == 0, f"Native cuBLAS initialization failed with status {rc}")
        self.workspace = torch.empty(
            torch.backends.cuda.cublas_workspace_size(), dtype=torch.uint8, device="cuda"
        )
        rc = self.lib.check_workspace(
            self.eager, ct.c_void_p(self.workspace.data_ptr()), ct.c_size_t(self.workspace.numel())
        )
        require(rc == 0, f"cuBLAS workspace setup failed with status {rc}")

    def close(self):
        require(self.lib.check_close(self.eager) == 0, "Native cuBLAS cleanup failed")
        require(self.lib.check_close(self.handle) == 0, "cuBLAS cleanup failed")

    def wmma(self, x, w):
        require(hasattr(self.lib, "check_wmma_fp32"), "Rebuild check_linear with WMMA support")
        t, k = x.shape
        n = len(w)
        require(
            x.dtype == w.dtype == BF and w.shape == (n, k) and n % 16 == k % 16 == 0,
            "Bad WMMA operands",
        )
        require(
            x.is_cuda and x.device == w.device and x.is_contiguous() and w.is_contiguous(),
            "Bad WMMA layout",
        )
        # Only pad independent output rows. Never pad or split the reduction axis.
        padded = torch.nn.functional.pad(x, (0, 0, 0, -t % 16))
        tensor_equal(padded[:t], x, "WMMA rows")
        out = torch.empty((len(padded), n), dtype=torch.float32, device=x.device)
        pointers = [v.data_ptr() for v in (padded, w, out)]
        require(all(p % 32 == 0 for p in pointers), "Unaligned WMMA buffer")
        rc = self.lib.check_wmma_fp32(
            self.handle, *(ct.c_void_p(p) for p in pointers), len(padded), n, k
        )
        require(rc == 0, f"WMMA failed with status {rc} for {(t, n, k)}")
        return out[:t]

    def __call__(self, x, w, *, parts=1, tile=0, tree=False, bf16_out=False):
        t, k = x.shape
        n = len(w)
        require(
            x.dtype == w.dtype == BF and w.shape == (n, k) and k % 256 == 0,
            "Bad GEMM operands",
        )
        require(
            x.is_cuda and x.device == w.device and x.is_contiguous() and w.is_contiguous(),
            "Bad layout",
        )
        require(n % parts == 0 and t > 0 and not (tree and (tile or bf16_out)), "Invalid GEMM blocking")
        out = torch.empty((t, n), dtype=BF if bf16_out else torch.float32, device=x.device)
        for j, block in enumerate(w.chunk(parts)):
            for row in range(0, t, tile or t):
                rows = min(tile or t, t - row)
                dest = out[row:, j * len(block) :]
                rc = self.lib.check_linear_v2(
                    self.eager if bf16_out else self.handle,
                    ct.c_void_p(x[row:].data_ptr()),
                    ct.c_void_p(block.data_ptr()),
                    ct.c_void_p(dest.data_ptr()),
                    rows,
                    len(block),
                    k,
                    n,
                    int(tree),
                    int(bf16_out),
                )
                require(
                    rc == 0,
                    f"CUDA linear failed with status {rc} for {(rows, len(block), k, n)}",
                )
        return out


# Fixed output schedules, measured independently on the first visual layer.
# Never change K, replace individual values or select a schedule by proximity.
# Each entire projection must match both the native BF16 destination and a
# separate FP32-destination computation with just one RN-even conversion.
FP32_TILES = {
    (275, Q * D, H): (64, Q * D),
    (275, H, FF): (128, 5120),
}
# Selected on independent synthetic operands before the full trace replay.
WMMA_SHAPES = {(193, H, Q * D), (193, H, FF)}


def fp32_control(api, x, w, original, method=None):
    t, n = len(x), len(w)
    shape = (t, n, x.shape[1])
    if method is None:
        method = "wmma_k16" if shape in WMMA_SHAPES else "tiled" if shape in FP32_TILES else "full"
    if method == "full":
        return original, None, method
    if method == "wmma_k16":
        return api.wmma(x, w), None, method
    require(method == "tiled" and shape[1:] in linear_schedule.TILES, "Invalid output tile")
    tile = linear_schedule.TILES[shape[1:]]
    rows, channels = tile
    # Only pad independent output rows and channels. The original K factor
    # pairs and their addresses inside each logical row are unchanged.
    tx = torch.nn.functional.pad(x, (0, 0, 0, -t % rows))
    tw = torch.nn.functional.pad(w, (0, 0, 0, -n % channels))
    tensor_equal(tx[:t], x, "row tiles")
    tensor_equal(tw[:n], w, "channel tiles")
    return api(tx, tw, tile=rows, parts=len(tw) // channels)[:t, :n], tile, "tiled"


def synthetic_trial(api, device, shape, seed, methods):
    """The only operands available to this trial are generated from its seed."""
    t, n, k = shape
    rng = torch.Generator(device=device).manual_seed(seed)
    x, w = (
        torch.randn((m, k), device=device, dtype=torch.float32, generator=rng).to(BF)
        for m in (t, n)
    )
    native = torch.nn.functional.linear(x[None], w)[0]
    direct = api(x, w, bf16_out=True)
    tensor_equal(direct, native, "synthetic BF16")
    require(torch.isfinite(native).all().item(), "Nonfinite synthetic output")
    trial = dict(native=sha(cpu_bits(native)), bf16=sha(cpu_bits(direct)), attempts=[])
    for method in methods:
        full = api(x, w) if method == "full" else None
        output, _, _ = fp32_control(api, x, w, full, method)
        rounded = output.to(BF)
        trial["attempts"].append(dict(method=method, sha256=sha(cpu_bits(rounded))))
        if torch.equal(rounded.view(torch.int16), native.view(torch.int16)):
            return method, trial
    raise AssertionError(f"No exact synthetic control for {shape}, seed={seed}, methods={methods}")


def calibrate(api, device, tokens):
    # The head is never searched. The holdout cannot change the pilot choice.
    first, second = linear_schedule.SEEDS
    selected, projections = {(V, H): "full"}, []
    for nk in linear_schedule.PROJECTIONS:
        shape = (tokens, *nk)
        method, pilot = synthetic_trial(api, device, shape, first, linear_schedule.candidates(nk))
        _, holdout = synthetic_trial(api, device, shape, second, (method,))
        selected[nk] = method
        projections.append(dict(shape=list(shape), method=method, pilot=pilot, holdout=holdout))
    return MappingProxyType(selected), dict(version=2, seeds=[first, second], projections=projections)


def rank_control(api, x, w, tile, parts):
    """BF16 diagnostic at rank shape. Never feed these values into a TP sum."""
    output = api(x, w, tile=tile, parts=parts, bf16_out=True)
    for i, rows in enumerate(x.split(tile or len(x))):
        for j, block in enumerate(w.chunk(parts)):
            y = torch.nn.functional.linear(rows[None], block)[0]
            r, c = i * tile, j * len(block)
            tensor_equal(output[r : r + len(rows), c : c + len(block)], y, "rank BF16 vs native")
    return output


def cpu_bits(x):
    require(x.dtype in (BF, torch.float32), "Unexpected buffer dtype")
    dtype = torch.uint16 if x.dtype == BF else torch.uint32
    return x.contiguous().view(dtype).cpu().numpy()


def identical(a, b, name):
    require(a.dtype == b.dtype and a.shape == b.shape, f"Shape/dtype mismatch at {name}")
    mismatch = a != b
    if mismatch.any():
        idx = np.unravel_index(mismatch.argmax(), a.shape)
        raise AssertionError(
            f"{name}: {int(mismatch.sum())} differing values, first at {list(map(int, idx))}, "
            f"recomputed={int(a[idx]):#x}, recorded={int(b[idx]):#x}"
        )


def tensor_equal(a, b, name):
    require(
        a.dtype == b.dtype == BF and a.shape == b.shape,
        f"Shape/dtype mismatch at {name}",
    )
    if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        raise AssertionError(f"Operand bits changed at {name}")


def partition(group, weights):
    """Pack by rank and invert the physical layout, including fused row offsets."""
    axis = 1 if group.split_k else 0
    pieces = [w.chunk(2, dim=axis) for w in weights]
    packed, logical = [], []
    for rank in range(2):
        chunks = [pair[rank] for pair in pieces]
        local = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0].contiguous()
        packed.append(local)
        logical.append(local.split([len(piece) for piece in chunks]))
    for proj, original, left, right in zip(group.outputs, weights, *logical, strict=True):
        tensor_equal(torch.cat((left, right), dim=axis), original, proj.weight)
    return packed, logical


def products(x, w, local_x, local_w, split_k, changed):
    """Check every changed dot's terms, before any addition, in bounded batches."""
    t, n = changed.shape
    k = x.shape[1]
    require((t, n) == (len(x), len(w)), "Unexpected mismatch mask")
    checked = 0
    for rank in range(2):
        a, b = local_x[rank], local_w[rank]
        width = a.shape[1]
        col = 0 if split_k else rank * len(b)
        start = rank * width if split_k else 0
        rows, cols = np.nonzero(changed[:, col : col + len(b)])
        checked += len(rows) * width
        for i in range(0, len(rows), 512):
            r = torch.as_tensor(rows[i : i + 512], device=x.device)
            c = torch.as_tensor(cols[i : i + 512], device=x.device)
            u = x[r, start : start + width].float()
            v = w[c + col, start : start + width].float()
            full = u * v
            local = a[r].float() * b[c].float()
            if not torch.equal(full.view(torch.int32), local.view(torch.int32)):
                raise AssertionError(f"Product mismatch on rank {rank}")
            # An audit of exact representability only. The model dot products
            # never use FP64. Two finite BF16 factors fit exactly in binary64.
            if not torch.equal(full.double(), u.double() * v.double()):
                raise AssertionError(f"Product outside exact FP32 range on rank {rank}")
    require(checked == int(changed.sum()) * k, "Incomplete product coverage")
    return checked


class Case:
    def __init__(self, cuda, merged, replay, model, device):
        self.engine = traces.Engine(cuda)
        self.folder = merged
        self.device = device
        self.m = traces.read_manifest(merged)
        replay_bytes = replay.read_bytes()
        self.sha256_replay = sha(replay_bytes)
        self.r = json.loads(replay_bytes, object_pairs_hook=traces.unique)
        self.observations = self.r["observations"]
        self.results = {}
        require(self.m["input_ids"] == self.engine.ids, "CUDA and merged prompt differ")
        for key, value in self.engine.info.items():
            require(self.m[key] == value, f"Merged metadata mismatch: {key}")
        for key in (
            "sha256_prompt",
            "tokens",
            "logits_rows",
            "sha256_directions",
            "sha256_image",
            "sha256_video",
        ):
            require(self.r.get(key) == self.m.get(key), f"Replay metadata mismatch: {key}")
        require(np.float32(self.m["sp"]) == np.float32(self.r["sp"]), "Replay SP mismatch")
        require(
            self.r["sha256_manifest"] == sha((merged / "manifest.json").read_bytes()),
            "Wrong replay",
        )
        require(
            self.r["torch"] == str(torch.__version__)
            and self.r["device"].startswith("cuda")
            and self.r["implementation"] == "eager"
            and self.r["transformers"] == "5.19.0"
            and self.r["sha256_modeling"] == traces.MODELING_SHA256
            and self.r["float32_matmul_precision"] == "highest"
            and self.r["allow_bf16_reduced_precision_reduction"] is False,
            "Unexpected native replay environment",
        )
        index = (model / "model.safetensors.index.json").read_bytes()
        require(sha(index) == self.r["sha256_index"], "Checkpoint index mismatch")
        require(
            sha((model / "config.json").read_bytes()) == self.r["sha256_config"],
            "Config mismatch",
        )
        self.index, self.root = json.loads(index)["weight_map"], model
        logical = {p.key for g in groups() for p in g.outputs}
        recorded = {k for k, v in self.observations.items() if v["operation"] == "linear"}
        require(logical == recorded and len(logical) == 417, "Incomplete replay linear set")

    def load(self, key, shape):
        name = key + ".bf16"
        require(self.m["shapes"][name] == list(shape), f"Bad shape for {name}")
        data = (self.folder / name).read_bytes()
        digest = sha(data)
        require(
            digest == self.m["sha256_tensors"][name] == self.observations[key]["sha256_input_file"],
            f"Digest mismatch for {key}",
        )
        values = np.frombuffer(data, dtype="<u2").reshape(shape)
        require(not np.any(values & 0x7F80 == 0x7F80), f"Nonfinite values in {key}")
        return values

    def operands(self, group):
        t = self.engine.rows if group.source == "final" else self.engine.n
        x = self.load(group.source, (t, group.k))
        shape = [t, group.k // 2 if group.split_k else group.k]
        ranks = self.engine.ranks(group.source + ".bf16", shape)
        inputs = [(r >> 16).astype("<u2") for r in ranks]
        if group.split_k:
            identical(np.concatenate(inputs, axis=1), x, group.source)
        else:
            for value in inputs:
                identical(value, x, group.source)

        def upload(bits):
            return torch.from_numpy(bits.copy()).view(BF).to(self.device)

        return upload(x), [upload(b) for b in inputs]

    def weights(self, group):
        values = []
        for p in group.outputs:
            with safe_open(self.root / self.index[p.weight], framework="pt", device="cpu") as file:
                w = file.get_tensor(p.weight)
                require(
                    w.dtype == BF and w.shape == (p.n, group.k),
                    f"Invalid weight {p.weight}",
                )
                values.append(w.to(self.device))
            require(torch.isfinite(values[-1]).all().item(), f"Nonfinite weight {p.weight}")
        return values

    def run_group(self, api, group, tile, up_rows=0):
        x, local_x = self.operands(group)
        weights = self.weights(group)
        packed, logical = partition(group, weights)
        stripe = group.stripe(len(x), tile, up_rows)
        # Tiled MLP forces dense GEMM even for a tail of 1 through 16 rows.
        tree = not stripe and len(x) <= 16
        outputs, rank_bf16 = [], []
        for rank in range(2):
            y = api(local_x[rank], packed[rank], tile=stripe, parts=group.parts, tree=tree)
            widths = [len(w) for w in logical[rank]]
            outputs.append(y.split(widths, dim=1))
            b = rank_control(api, local_x[rank], packed[rank], stripe, group.parts)
            rank_bf16.append(b.split(widths, dim=1))
        for i, (p, w) in enumerate(zip(group.outputs, weights, strict=True)):
            partials = [out[i] for out in outputs]
            row = self.check_projection(api, group, p, x, w, local_x, [a[i] for a in logical], partials)
            row.update(
                kernel="narrow" if tree else "cublasGemmEx",
                tile=stripe,
                parts=group.parts,
                rank_bf16_native_different=[0, 0],  # rank_control rejects any differing bit.
                rank_bf16_sha256=[sha(cpu_bits(r[i])) for r in rank_bf16],
                rank_bf16_vs_rounded_accumulator=[
                    int((r[i].view(torch.int16) != v.to(BF).view(torch.int16)).sum())
                    for r, v in zip(rank_bf16, partials, strict=True)
                ],
                rank_shape=[len(x), len(packed[0]) // group.parts, packed[0].shape[1]],
            )
            self.results[p.key] = row

    def check_projection(self, api, group, p, x, w, local_x, local_w, partials):
        t = len(x)
        name, dims = p.accumulator + ".f32", list(p.dims)
        derived = self.m["derived"][p.key + ".bf16"]
        require(
            derived["source"] == name and derived["layout"] == ("sum" if group.split_k else "split"),
            f"Incorrect merged layout at {p.key}",
        )
        if not group.split_k:
            dims[0] //= 2
        shape = [t, *dims]
        recorded = self.engine.ranks(name, shape)
        for rank in range(2):
            identical(
                cpu_bits(partials[rank]).reshape(shape),
                recorded[rank],
                f"rank{rank}/{name}",
            )
        combined = partials[0] + partials[1] if group.split_k else torch.cat(partials, dim=1)
        shape = [t, *p.dims]
        candidate = cpu_bits(combined.to(BF)).reshape(shape)
        identical(candidate, self.load(p.key, shape), p.key)

        # Change only GEMM shape / reduction schedule. Cross-check the fully
        # unsharded GEMM against actual native BF16 PyTorch linear dispatch.
        method = None if api.calibrated is None else api.calibrated[(len(w), x.shape[1])]
        native = torch.nn.functional.linear(x[None], w)[0]
        destination = api(x, w, bf16_out=True)
        full = api(x, w)
        control, tile, method = fp32_control(api, x, w, full, method)
        ref = cpu_bits(native).reshape(shape)
        require(not np.any(ref & 0x7F80 == 0x7F80), f"Nonfinite native output at {p.key}")
        bf16_bits = cpu_bits(destination).reshape(shape)
        plain_bits = cpu_bits(full.to(BF)).reshape(shape)
        control_bits = plain_bits if method == "full" else cpu_bits(control.to(BF)).reshape(shape)
        require(not np.any(plain_bits & 0x7F80 == 0x7F80), f"Nonfinite FP32 control at {p.key}")
        require(not np.any(control_bits & 0x7F80 == 0x7F80), f"Nonfinite {method} at {p.key}")
        bf16_diff, fp32_diff = bf16_bits != ref, control_bits != ref
        changed = ref != candidate
        different = int(changed.sum())
        extra = (plain_bits != ref) & ~changed
        row = {
            "source": group.source,
            "weight": p.weight,
            "shape": shape,
            "split_k": group.split_k,
            "rank_elements": [a.size for a in recorded],
            "rank_sha256": [sha(a) for a in recorded],
            "elements": ref.size,
            "different": different,
            "sha256_native_bytes": sha(ref),
            "sha256_merged_bytes": sha(candidate),
            "full_gemm_native_different": int((bf16_diff | fp32_diff).sum()),
            "full_bf16_native_different": int(bf16_diff.sum()),
            "full_fp32_native_different": int(np.count_nonzero(plain_bits != ref)),
            "control_fp32_native_different": int(fp32_diff.sum()),
            "fp32_control_method": method,
            "fp32_control_tile": tile,
            "sha256_full_bf16": sha(bf16_bits),
            "sha256_full_fp32_rounded": sha(plain_bits),
            "sha256_control_fp32_rounded": sha(control_bits),
            "extra_control_products": (
                products(x, w, local_x, local_w, group.split_k, extra.reshape(t, -1)) if extra.any() else 0
            ),
            "checked_products": products(x, w, local_x, local_w, group.split_k, changed.reshape(t, -1)),
        }
        if method == "wmma_k16":
            row["sha256_wmma_fp32"] = sha(cpu_bits(control))
        obs = self.observations[p.key]
        require(
            obs["inputs"] == [group.source] and obs["derived"],
            f"Wrong operand for {p.key}",
        )
        keys = ["elements", "different"]
        if "sha256_native_bytes" in obs:
            keys.append("sha256_native_bytes")
        if different:
            index = np.unravel_index(changed.argmax(), shape)
            offset = np.unravel_index(changed.argmax(), (t, p.n))
            row.update(
                different_rows=int(changed.reshape(t, -1).any(1).sum()),
                max_abs=float((native.float() - combined.to(BF).float()).abs().max()),
                first_index=list(map(int, index)),
                native_bits=f"{ref[index]:04x}",
                recorded_bits=f"{candidate[index]:04x}",
                full_fp32=f"{int(full[offset].view(torch.int32)) & 0xFFFFFFFF:08x}",
                control_fp32=f"{int(control[offset].view(torch.int32)) & 0xFFFFFFFF:08x}",
                full_bf16=f"{bf16_bits[index]:04x}",
                joined_fp32=f"{int(combined[offset].view(torch.int32)) & 0xFFFFFFFF:08x}",
            )
            keys.extend(
                (
                    "different_rows",
                    "max_abs",
                    "first_index",
                    "native_bits",
                    "recorded_bits",
                )
            )
        for key in keys:
            if row[key] != obs[key]:
                raise AssertionError(f"Native replay mismatch at {p.key}/{key}: {row[key]} vs {obs[key]}")
        return row

    def report(self, api):
        rows = list(self.results.values())
        counts = {
            "tensors": len(rows),
            "changed_tensors": sum(bool(r["different"]) for r in rows),
            "elements": sum(r["elements"] for r in rows),
            "different": sum(r["different"] for r in rows),
        }
        require(
            all(self.r["groups"]["linear"][k] == v for k, v in counts.items()),
            "Replay aggregate mismatch",
        )
        other = sum(r["full_gemm_native_different"] for r in rows)
        return dict(
            status="unresolved" if other else "witnessed",
            **counts,
            **self.engine.info,
            sha256_manifest=self.r["sha256_manifest"],
            sha256_replay=self.sha256_replay,
            sha256_index=self.r["sha256_index"],
            sha256_config=self.r["sha256_config"],
            torch=str(torch.__version__),
            cublas=api.version,
            native_workspace_bytes=api.workspace.numel(),
            device=str(self.device),
            native_hashes=sum("sha256_native_bytes" in self.observations[k] for k in self.results),
            fp32_rank_files=2 * len(rows),
            fp32_rank_elements=sum(sum(r["rank_elements"]) for r in rows),
            full_gemm_native_different=other,
            full_bf16_native_different=sum(r["full_bf16_native_different"] for r in rows),
            full_fp32_native_different=sum(r["full_fp32_native_different"] for r in rows),
            control_fp32_native_different=sum(r["control_fp32_native_different"] for r in rows),
            rank_bf16_native_different=sum(sum(r["rank_bf16_native_different"]) for r in rows),
            rank_bf16_vs_rounded_accumulator=sum(sum(r["rank_bf16_vs_rounded_accumulator"]) for r in rows),
            extra_control_products=sum(r["extra_control_products"] for r in rows),
            checked_products=sum(r["checked_products"] for r in rows),
            observations=self.results,
        )


@torch.inference_mode()
def run(case, library, tile, up_rows=0, dynamic=False, calibrate_controls=False):
    torch.cuda.set_device(case.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    api = Gemm(library, dynamic)
    try:
        if calibrate_controls:
            require(dynamic, "Synthetic calibration requires --dynamic")
            api.calibrated, calibration = calibrate(api, case.device, case.engine.n)
        for group in groups():
            case.run_group(api, group, tile, up_rows)
        report = case.report(api)
        report.update(tile=tile, up_rows=up_rows, dynamic_libraries=api.libraries)
        if calibrate_controls:
            calibration["environment"] = linear_schedule.environment(report)
            report["fp32_calibration"] = calibration
        return report
    finally:
        api.close()


@torch.inference_mode()
def self_test(api):
    """A CPU calculation of the narrow tree, plus pitched, tiled GEMM checks."""
    rng = torch.Generator().manual_seed(393)
    count = 0
    for k in (2048, 6656, 9984):
        x, w = (torch.randn((m, k), generator=rng).to(BF) for m in (16, 12))
        # The generated BF16 products are exactly representable in FP32.
        terms = x.float().numpy()[:, None, :] * w.float().numpy()[None, :, :]
        lanes = np.zeros((16, len(w), 32, 2), dtype="<f4")
        for chunk in terms.reshape(16, len(w), -1, 32, 4, 2).transpose(2, 4, 0, 1, 3, 5):
            for pair in chunk:
                lanes += pair
        sums = lanes[..., 0] + lanes[..., 1]
        while sums.shape[-1] > 1:
            lo, hi = np.split(sums, 2, axis=-1)
            sums = lo + hi
        expected = sums[..., 0].view("<u4")
        x, w = x.cuda(), w.cuda()
        for t in range(1, 17):
            candidate = api(x[:t], w, tree=True, parts=4 if k == H else 1)
            identical(cpu_bits(candidate), expected[:t], f"narrow T={t}, K={k}")
            count += candidate.numel()
    # Small integers keep every possible partial sum exact. Include a short
    # final tile, and four independently pitched writes per output row.
    x, w = (torch.randint(-3, 4, (m, 512), generator=rng).to(BF) for m in (37, 128))
    actual = api(x.cuda(), w.cuda(), tile=17, parts=4)
    expected = cpu_bits(x.float() @ w.float().T)
    identical(cpu_bits(actual), expected, "pitched GEMM")
    ordered = api.wmma(x.cuda(), w.cuda())
    identical(cpu_bits(ordered), expected, "ordered WMMA")
    return dict(status="exact", narrow_fp32=count, gemm_fp32=actual.numel(), wmma_fp32=ordered.numel())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("cuda", "merged", "replay"):
        parser.add_argument(name, type=Path, nargs="?")
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--tile", choices=(0, 1024, 2048, 4096), type=int, default=1024)
    parser.add_argument("--up-rows", type=int, default=0, help="MLP gate/up tile rows (0 disables tiling)")
    parser.add_argument("--dynamic", action="store_true", help="use runtime cuBLAS and cuBLASLt")
    parser.add_argument(
        "--calibrate-controls", action="store_true", help="freeze FP32 controls on two synthetic seeds"
    )
    parser.add_argument("--library", type=Path)
    parser.add_argument("--compile-only", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.up_rows < 0:
        parser.error("--up-rows must be nonnegative")
    if args.compile_only:
        build(args.compile_only, args.dynamic)
        return 0
    if not (args.self_test or all((args.cuda, args.merged, args.replay))) or args.device.type != "cuda":
        parser.error("Expected CUDA_CASE MERGED_CASE REPLAY_JSON and a CUDA device")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            lib = args.library or Path(tmp) / "check_linear.so"
            if not args.library:
                build(lib, args.dynamic)
            if args.self_test:
                torch.cuda.set_device(args.device)
                api = Gemm(lib, args.dynamic)
                try:
                    report = self_test(api)
                    report.update(cublas=api.version, dynamic_libraries=api.libraries)
                finally:
                    api.close()
                print(json.dumps(report))
                return 0
            case = Case(args.cuda, args.merged, args.replay, MODEL, args.device)
            report = run(
                case, lib, args.tile, args.up_rows, args.dynamic, args.calibrate_controls
            )
    except AssertionError as exc:
        print(json.dumps({"status": "unresolved", "error": str(exc)}))
        return 1
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}))
        return 2
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(report["status"] != "witnessed")


if __name__ == "__main__":
    sys.exit(main())
