"""Bind the reviewed CUDA fragments to the proof. Never execute text from the source tree."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

CUDA = Path(__file__).resolve().parents[2] / "cuda"


@dataclass(frozen=True)
class Codec:
    sign_shift: int
    prefix_sub: int
    padding_end: int
    base_limit: int
    overflow_limit: int
    capacity: int
    patch_mask: int
    distance: int
    position_offset: int
    bias: int
    index_mask: int
    reset: int
    selectors: tuple[int, ...]


def span(src, start, stop):
    begin = src.index(start)
    return src[begin : src.index(stop, begin)]


def reviewed(label, text, expected):
    # Keep token boundaries and preprocessor lines. Ignore indentation and empty lines.
    body = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    digest = hashlib.sha256(body.encode()).hexdigest()
    if digest != expected:
        raise ValueError(f"{label} changed, review the source-to-model translation ({digest})")


def bind(codec, engine, ops):
    """Use selected operands directly. Pin the rest of each reviewed fragment."""
    body = span(codec, "struct Matrix {", "__device__ __forceinline__ float warpsum(")

    def read(prefix, suffix, bits=16, count=1):
        nonlocal body
        pattern = rf"(?<={re.escape(prefix)})(0x[0-9a-fA-F]+|[0-9]+)(?={re.escape(suffix)})"
        values = tuple(int(x, 0) for x in re.findall(pattern, body))
        if len(values) != count or any(x >= 1 << bits for x in values):
            raise ValueError(f"Unexpected CUDA literal following {prefix!r}")
        body = re.sub(pattern, "@", body)
        return values[0] if count == 1 else values

    src = Codec(
        sign_shift=read("cd |= (u >> ", ")", 5),
        prefix_sub=read("__popc(mask & ((1u << i) - ", "))"),
        padding_end=read("if (i > count && i < ", ")"),
        base_limit=read("if (base > ", " || count"),
        overflow_limit=read("|| count > ", ")"),
        capacity=read("static constexpr int slots = ", ";"),
        patch_mask=read("unsigned m = ", "u << shift"),
        distance=read("if ((v >> 8) + ", " >= base)"),
        position_offset=read("((v & 255) + ", ") << 6"),
        bias=read("unsigned bias = ", "u <<"),
        index_mask=read("ext[(t >> 6) & ", "]"),
        reset=read("err[1] = ", ";"),
        selectors=read(", a, ", ")", count=2) + read(", h, ", ")", count=2),
    )
    reviewed(
        "matrix, encode, expand, unpack and item",
        body,
        "5782964479ac3a3543cb41e051101b0c99fe88cf40566160189d99251d839653",
    )
    reviewed(
        "mv input",
        span(codec, "int row = blockIdx.x * 4", "\n#pragma unroll\n"),
        "7bef9ad57e95eadc1ffca5235a5daed67f6cfcedcd610be910038d0c7367c787",
    )
    loader = (
        span(engine, "void sync() {", "B *gain()")
        + span(engine, "Matrix load(", '#include "draft_rank.cuh"')
        + span(engine, "bad = alloc<int>(2);", "CHECK(cudaHostAlloc(&staging")
        + span(engine, "template <int T> void narrow(", "void mat(Matrix w,")
        + span(engine, "auto wt = (B *)w.data;", "float one = 1.f")
        + span(ops, "constexpr int H =", "\n")
    )
    reviewed(
        "loader, counter, dimension bounds and packed/raw dispatch",
        loader,
        "3b145e8f50a39e4a9b6522f1dd85ea67c98585b35f61527a1d328b4a41041c87",
    )
    return src


def read_source():
    return tuple((CUDA / name).read_text() for name in ("codec.cuh", "engine.cu", "ops.cuh"))
