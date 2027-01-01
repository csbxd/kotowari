"""Replay all 13 global vision attention layers on direct 16-head Coder393 traces."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch

from checks import native_vision as native
from checks.compare_traces import require, sha, unique

LAYERS = (*range(3, 48, 4), 49)
LIMIT, WIDTH = 16384, 1536
PREFIX_SHA = "0fe436e0ed44da33a57ee45c7cb93e86b1ebbd2b78676268b01ea59223f65830"


def read(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=unique), sha(data)


def manifest(record):
    ((t, h, w),) = record["image_grid_thw"]
    require(
        all(type(x) is int for x in (t, h, w))
        and t == 1
        and record["shapes"] == native.layout(h, w)
        and record["image_tokens"] == h * w // 4
        and record["versions"] == native.VERSIONS
        and record["implementation_sha256"] == native.SOURCE_HASHES
        and record["checkpoint_sha256"] == native.CHECKPOINT_HASHES
        and re.fullmatch("[0-9a-f]{64}", record["source_sha256"])
        and record["attention"] == "eager"
        and record["device"].startswith("cuda")
        and record["preprocess_only"] is False
        and record["replay_sha256"] is None
        and not {"eager_head_batch", "head_batch_scope", "reduction_checks"}.intersection(record),
        "Expected a complete, unsplit, direct CUDA reference",
    )
    return h * w


def operand(folder, layer, field, n):
    f = folder / f"layer.{layer}.{field}.bf16"
    require(f.stat().st_size == n * WIDTH * 2, f"Wrong byte length for {f.name}")
    data = bytearray(f.read_bytes())
    a = torch.frombuffer(data, dtype=torch.int16).view(n, WIDTH)
    require(torch.isfinite(a.view(torch.bfloat16)).all().item(), f"Nonfinite {f.name}")
    return a, sha(data)


def compare(actual, expected):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype == torch.int16, "BF16 bits")
    mismatch = np.not_equal(actual.numpy(), expected.numpy())
    count = int(np.count_nonzero(mismatch))
    result = dict(elements=expected.numel(), different=count, actual_sha256=sha(actual.numpy()))
    if count:
        i, j = divmod(int(mismatch.argmax()), WIDTH)
        result.update(first=[i, j], native_bits=int(expected[i, j]) & 65535, actual_bits=int(actual[i, j]) & 65535)
    return result


def compile_worker(library):
    src = Path(__file__).with_suffix(".cu")
    sources = [Path(__file__), src, Path("cuda/engine.cu"), *sorted(Path("cuda").glob("*.cuh"))]
    recorded = {f.name: native.digest(f) for f in sources}
    subprocess.run(
        [
            os.environ.get("NVCC", "nvcc"), "-O3", "-std=c++17", "-arch=sm_89",
            "-allow-unsupported-compiler", "--expt-relaxed-constexpr", "-Xcompiler=-pthread",
            "-Xcompiler=-fPIC", "--shared", "-Icuda", src, "-lcublas", "-lcublasLt", "-o", library,
        ],
        check=True,
    )
    require(all(native.digest(f) == recorded[f.name] for f in sources), "Sources changed while compiling")
    return {**recorded, "adapter": native.digest(library)}


class Worker:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library.resolve()))
        self.lib.vision_open.argtypes = [ct.c_void_p] * 3
        self.lib.vision_open.restype = ct.c_int
        self.lib.vision_attend.argtypes = [ct.c_int] + [ct.c_void_p] * 4
        self.lib.vision_attend.restype = self.lib.vision_close.restype = None
        self.lib.vision_close.argtypes = []
        # Guard both ends and poison the unused rows, including any keys
        # beyond a synthetic prefix. The two weight banks must stay intact.
        self.scores = torch.empty((312 << 20) + 8192, dtype=torch.uint8, device="cuda")
        self.weights = torch.full(((169 << 20) + 8192,), 255, dtype=torch.uint8, device="cuda")
        self.rows = torch.empty((4, LIMIT + 2, WIDTH), dtype=torch.int16, device="cuda")
        self.plans = self.lib.vision_open(
            torch.cuda.current_stream().cuda_stream, self.scores[4096:].data_ptr(), self.weights[4096:].data_ptr()
        )
        require(self.plans == (LIMIT - 3072) // 4, "Incomplete Lt layout sweep")

    def __call__(self, qkv, n):
        require(len(qkv) == 3 and 0 < n <= LIMIT and n % 4 == 0, "Invalid attention shape")
        self.rows.fill_(-1)
        self.scores.fill_(255)
        active = self.rows[:, 1:n + 1]
        for dst, src in zip(active[:3], qkv, strict=True):
            require(src.shape[0] >= n and src.shape[1:] == (WIDTH,) and src.dtype == torch.int16, "Bad QKV")
            dst.copy_(src[:n])
        self.lib.vision_attend(n, *(v.data_ptr() for v in active))
        require(torch.isfinite(active[3].view(torch.bfloat16)).all().item(), "Unwritten or nonfinite output")
        require(all(torch.equal(x, y[:n]) for x, y in zip(active[:3], qkv, strict=True)), "Modified QKV")
        require((self.rows[:, 0] == -1).all() and (self.rows[:, n + 1:] == -1).all(), "Row guard")
        end = 4096 + 2 * 16 * n * (n if n <= 3072 else 256)
        require((self.scores[:4096] == 255).all() and (self.scores[end:] == 255).all(), "Score guard")
        return active[3].cpu()

    def close(self):
        self.lib.vision_close()
        before = self.weights[:4096 + (168 << 20)]
        require((before == 255).all() and (self.weights[-4096:] == 255).all(), "Lt workspace guard")


def run(args):
    from checks import native_vision_blas as blas

    require(str(torch.__version__) == "2.16.0+cu132", "Expected PyTorch 2.16.0+cu132")
    torch.cuda.set_device(args.device)
    require(torch.cuda.get_device_capability() == (8, 9), "Expected SM89")
    torch.set_num_threads(2)
    anchors = None
    if args.anchors:
        anchors, digest = read(args.anchors)
        require(digest == PREFIX_SHA, "Wrong prefix inventory")
    traces, prefixes = [], []
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        so = Path(tmp) / "vision.so"
        build = compile_worker(so)
        worker = Worker(so)
        try:
            libs = blas.libraries()
            blas.require_native_blas(libs)
            hashes = {k: v["sha256"] for k, v in libs["loaded"].items()}
            for folder in args.traces:
                source, digest = read(folder / "manifest.json")
                n = manifest(source)
                previous, _ = read(folder / "blas.json")
                blas.require_native_blas(previous)
                require(hashes == {k: v["sha256"] for k, v in previous["loaded"].items()}, "BLAS mismatch")
                records = []
                for layer in LAYERS:
                    operands, files = [], {}
                    for key in ("q", "k", "v", "attention"):
                        x, files[key] = operand(folder, layer, key, n)
                        operands.append(x)
                    qkv = [t.cuda() for t in operands[:3]]
                    checks = compare(worker(qkv, n), operands[3])
                    records.append(dict(layer=layer, files=files, **checks))
                    if anchors and layer == 3 and files == anchors["global_layers"]["3"]:
                        require(not prefixes and n == LIMIT, "Ambiguous maximum-grid capture")
                        for length, expected in anchors["lengths"].items():
                            size = int(length)
                            got = sha(worker(qkv, size).numpy())
                            prefixes.append(dict(n=size, actual_sha256=got, exact=got == expected))
                traces.append(dict(manifest_sha256=digest, grid=source["image_grid_thw"], layers=records))
        finally:
            worker.close()
    require(not anchors or len(prefixes) == 126, "Missing original maximum-grid operands")
    different = sum(layer["different"] for trace in traces for layer in trace["layers"])
    return dict(
        kind="vision_attention", build=build, blas=hashes, layouts=worker.plans, direct=traces,
        anchors_sha256=PREFIX_SHA if anchors else None, prefixes=prefixes, different=different,
        passed=different == 0 and all(row["exact"] for row in prefixes),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path, nargs="+", help="Original native_vision image directories")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--anchors", type=Path, help="Also verify the pinned 126 maximum-image prefixes")
    with torch.inference_mode():
        report = run(p.parse_args())
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
