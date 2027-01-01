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
    body_stride: int
    code_offset: int
    low_shift: int
    code_shift: int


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

    def load_shift(pointer):
        # A pointer displacement counts typed elements, not bytes. Accept
        # explicit offsets so that Z3, not the digest, checks shifted loads.
        nonlocal body
        pattern = rf"__ldcs\({pointer}(?: \+ ([0-9]+))?\)"
        (offset,) = re.findall(pattern, body)
        body = re.sub(pattern, f"__ldcs({pointer}@)", body)
        return int(offset or 0)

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
        body_stride=read("auto d = src + size_t(b) * ", ";"),
        code_offset=read("reinterpret_cast<const unsigned *>(d + ", ") + i;"),
        low_shift=load_shift("lo"),
        code_shift=load_shift("hi"),
    )
    reviewed(
        "matrix, encode, expand, unpack and item",
        body,
        "0a1f14aae896dfe39e52801c8ffa73e1606f8ace7e5840144878457a752a4624",
    )
    reviewed(
        "packed streaming dispatch, raw input, FMA order and warp reduction",
        codec[codec.index("__device__ __forceinline__ float warpsum(") :],
        "6425be6aad608ca98077da58d6708c8a055bc09b6ee3ac835393d473a27bd6f9",
    )
    loader = (
        span(engine, "void sync() {", "B *gain()")
        + span(engine, "Matrix load(", '#include "draft_rank.cuh"')
        + span(engine, "bad = alloc<int>(2);", "CHECK(cudaHostAlloc(&staging")
        + span(engine, "template <int T> void narrow(", "float one = 1.f")
        + span(ops, "constexpr int H =", "\n")
    )
    reviewed(
        "loader, counter, dimension bounds and packed/raw dispatch",
        loader,
        "98c7665e49ea35e1b4c562479c605d2804dffc58bd42aaeae9f8d5747eafb883",
    )
    return src


def read_source():
    return tuple((CUDA / name).read_text() for name in ("codec.cuh", "engine.cu", "ops.cuh"))
