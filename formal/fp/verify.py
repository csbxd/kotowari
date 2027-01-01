# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==4.15.4.0", "transformers==5.19.0"]
# ///
"""Check the text arithmetic contract. Requires a C++17 compiler, no CUDA."""

import argparse
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import fused
import ieee
import oracle
import prefill

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def extract(source, pattern):
    (match,) = re.finditer(pattern, source, flags=re.DOTALL)
    return match[0]


def ordered(text, *parts):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.DOTALL)
    text = "".join(text.split())
    for part in parts:
        _before, found, text = text.partition("".join(part.split()))
        if not found:
            raise ValueError(f"source binding needs review: {part}")


def engine_bindings(engine, attention, codec):
    # Lexical change detectors for the interfaces that are not compiled
    # into the arithmetic harness. They are not a proof of CUDA dispatch.
    ordered(
        engine,
        '#include "ops.cuh"',
        '#include "native_attention.cuh"',
        "cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)",
        "cudaMemcpyToSymbol(freq, ROPE_FREQ_BITS, sizeof(ROPE_FREQ_BITS))",
        "CUDA_R_16BF, w.k",
        "CUDA_R_16BF, w.k",
        "CUDA_R_32F, ld ? ld : w.n, CUBLAS_COMPUTE_32F",
        "norm<true><<<t,512,0,s>>>",
        "preparekv<<<dim3(t,17),64,0,s>>>",
        "residual<<<t,512,0,s>>>",
        "project<<<t,512,0,s>>>",
        "norm<false><<<n,512,0,s>>>",
        "vector<int> step(",
        "r.start(t);",
        "for (int i=0;i<52;i++) for (int ff=0;ff<2;ff++)",
        "if(ff) r.mlp(i,t,dst); else r.attn(i,pos,t,dst);",
        # DFlash reads the BF16 result after the FFN residual and optional SP.
        "r.finish(i,ff,t); if (ff && record_features && i % 12 == 1) {"
        "int off = max(0, t - 2048);"
        "tap_feature<<<t - off, 256, 0, r.s>>>(r.x + off * H, r.d.feature, r.id, i / 12); }",
        "r.last(t,out);",
    )
    ordered(
        attention,
        "active[i] = !SkipEmpty || (off < end && off + lanes > start);",
        "v.x[l] = active[i] ? probability(a[i][l], sum) : B(0.f);",
        "out.x[i] = B(tile[w][lane * lanes + i]);",
        "z += part[p * stride + i];",
        "out[i] = B(z);",
        '#include "native_long.cuh"',
        '#include "native_prefill.cuh"',
        "if (!batch.local && batch.past >= 65536) return long_attention(q,k,v,out,score,batch,n,s);",
        "dot_narrow<<<",
        "score, CUDA_R_16BF, ld, CUBLAS_COMPUTE_32F",
        "if (segments == 1 && batch.local && !batch.narrow)",
        "softmax<All, true><<<",
        "softmax<All><<<",
        "softmax<Peak><<<",
        "merge_stats<true><<<",
        "softmax<Sum><<<",
        "merge_stats<false><<<",
        "softmax<Normalize><<<",
        "value_narrow<<<",
        "out, CUDA_R_16BF, dim, CUBLAS_COMPUTE_32F",
        "merge_values<<<",
        "if (!local && ((t >= 256 && past >= 8192) || (t >= 64 && past >= 65536)))",
        "int tile = past + t <= 262144 ? 512 : 128;",
        "for (int u = 0; u < t; u += tile)",
        "int rows = std::min(t - u, tile), n = past + u + rows;",
        "Batch batch{past + u, rows, ceildiv(n, 16) * 16, false, false};",
        "prefill::run(q + u * A, k, v, out + u * A, work, batch, n, s);",
        "Batch batch{start - skip, rows, ld, local, narrow};",
        "if (local && !narrow && n == 2303 && skip + ld <= past + t) n = ld;",
        "run(handle, q + u * A, k + skip * dim, v + skip * dim, out + u * A, work, batch, n, s);",
    )
    ordered(
        codec,
        "template <bool Streaming = false>",
        "uint4 expand(const unsigned char *src, int blocks, int b, unsigned i)",
        "auto d = src + size_t(b) * 384;",
        "auto *lo = reinterpret_cast<const uint2 *>(d) + i;",
        "auto *hi = reinterpret_cast<const unsigned *>(d + 256) + i;",
        "uint2 l = Streaming ? __ldcs(lo) : *lo;",
        "unsigned c = Streaming ? __ldcs(hi) : *hi;",
        "uint4 v = expand(src, blocks, tid / 32, tid % 32);",
        "float sum[T][2] = {};",
        "int cols = w.k / 256;",
        "for (int z=0; z<cols; z++)",
        "int b = row * cols + z;",
        "uint4 a = Pack ? expand<true>(w.data, w.n * cols, b, lane) : ((const uint4 *)w.data)[b * 32 + lane];",
        "for (int t=0; t<T; t++)",
        "uint4 v = x[(t * cols + z) * 32 + lane];",
        "for (int j=0; j<8; j++)",
        "sum[t][j % 2] = fmaf(item(a, j), item(v, j), sum[t][j % 2]);",
        "warpsum(sum[t][0] + sum[t][1]);",
        "if (!lane) y[t * w.n + row] = r;",
    )
    for option in ("--use_fast_math", "-use_fast_math", "-ftz=true", "-prec-div=false", "-ffast-math"):
        if option in (ROOT / "Makefile").read_text():
            raise ValueError("unsupported arithmetic flags " + option)
    methods = [
        extract(engine, rf"    void {name}\(.*?\n    }}")
        for name in ("start", "attn", "mlp", "finish", "last")
    ]
    return re.sub(r"<<<.*?>>>", "", "\n".join(methods), flags=re.DOTALL)


def compile_trace(folder, ops, attention, codec, engine, *, mutate_schedule=False):
    (folder / "engine.inc").write_text(engine_bindings(engine, attention, codec))
    (folder / "mv.inc").write_text(extract(codec, r"template <int T, bool Pack>.*?\n}"))
    # Keep device function bodies intact. Extract synchronization primitives
    # for a separate multiset interpretation. Keep integer position symbolic.
    warp = extract(codec, r"__device__ __forceinline__ float warpsum\(.*?\n}")
    block = extract(ops, r"__device__ float bsum\(.*?\n}")
    constants = extract(attention, r"constexpr int stripe = [^;]+;")
    reduction = extract(
        attention,
        r"template <bool Max> __device__ __forceinline__ float combine\(.*?"
        r"template <bool Max> __device__ __forceinline__ float block_reduce\(.*?\n}",
    )
    (folder / "reducers.inc").write_text(
        f"{warp}\n{block}\nnamespace reduction {{\n{constants}\n{reduction}\n}}\n"
    )
    header = ops.replace(block, "").replace("int pos, bool local", "Position pos, bool local")
    front = extract(attention, r"constexpr int heads = .*?struct alignas\(16\) Pack \{.*?\n};")
    softmax = extract(attention, r"enum Pass .*?template <bool Max> __global__ void merge_stats\(.*?\n}")
    long_path = (ROOT / "cuda/native_long.cuh").read_text()
    fused.check(long_path)
    fused.bind(long_path, folder, extract)
    prefill.bind((ROOT / "cuda/native_prefill.cuh").read_text(), long_path, folder, extract)
    if mutate_schedule:
        # Mutate only the captured programs after their digest checks.
        selector = folder / "replay_run.inc"
        selector.write_text(change(selector.read_text(), "segments <= 64", "segments < 64"))
        long_path = change(
            long_path, "part[row * gridDim.y + segment] = sum;", "part[row * gridDim.y + blockIdx.y] = sum;"
        )
    softmax += "\n" + extract(
        long_path, r"__global__ void merge_dot_peaks\(.*?__global__ void sum_logits\(.*?\n}"
    )
    (folder / "long_score.inc").write_text(
        extract(long_path, r"float f = key \+ l.*?peak = fmaxf\(peak, f\);")
    )
    (folder / "long_value.inc").write_text(extract(long_path, r"p.x\[l\] = probability\(.*?;"))
    # The CUDA pack is a vectorized aligned load/store. The host terms are
    # non-trivial C++ objects, so implement these two copies elementwise.
    (folder / "ops.inc").write_text(
        header
        + "\nnamespace native_attn {\n"
        + front
        + """
Pack read8(const B *x) {
    Pack p;
    for (int i = 0; i < lanes; ++i) p.x[i] = x[i];
    return p;
}
void write8(B *x, Pack p) {
    for (int i = 0; i < lanes; ++i) x[i] = p.x[i];
}
"""
        + softmax
        + "\n}\n"
    )
    exe = folder / "trace"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O1",
            "-I",
            str(folder),
            str(HERE / "trace.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    # Stream the terms to bound peak memory. Counter equality checks repeated
    # leaves too. It never accepts a set where a multiset is required.
    with subprocess.Popen([str(exe)], stdout=subprocess.PIPE, text=True) as proc:
        facts = Counter(line.rstrip() for line in proc.stdout)
        if proc.wait():
            raise RuntimeError("symbolic execution failed")
    return facts


def check_terms(reference, actual):
    if actual != reference:
        missing, unexpected = reference - actual, actual - reference
        raise ValueError(
            f"graph mismatch, missing {missing.total()} and unexpected {unexpected.total()}\n"
            f"required: {next(iter(missing), '-')}\nobserved: {next(iter(unexpected), '-')}"
        )
    print(f"MATCH {actual.total()} source-derived terms, reduction inputs and ordered dispatch events")


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError("mutation needs review: " + old)
    return source.replace(old, new)


def check_layout_mutants(folder):
    # Run just the layout interpreters on modified copies of the real
    # expressions. A compilation error or arbitrary exception cannot pass.
    harness = r"""
#include <stdexcept>
#include <string>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
struct { int x; } blockIdx, blockDim, threadIdx;
namespace native_attn { constexpr int dim = 128, lanes = 8, heads = 16; }
#include "panel.hpp"
#include "long_layout.hpp"
#include "mv.hpp"
int main() {
    try {
        panel_map::check();
        long_layout::check();
        narrow::check<2>(2048);
    } catch (const std::runtime_error &e) {
        return std::string(e.what()) == EXPECTED ? 0 : 2;
    }
    return 1;
}
"""
    exe = folder / "bad-panel"
    compiler = [os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(HERE), "-I", str(folder)]
    prefill_error = "panel store/load coordinate mismatch"
    for label, old, new, reason in (
        ("replay_q_load", "load16<false, true>", "load16<false, false>", prefill_error),
        ("replay_v_load", "load16<true, true>", "load16<true, Step != 16>", prefill_error),
        ("replay_prefetch", "(1 - cur)", "cur", prefill_error),
        ("long_channels", "d += 16", "d += 32", "long QK contraction order changed"),
        ("long_score_shape", "(r & 7)", "(r & 3)", "long panel coordinate mismatch"),
        ("long_value_shape", "mx = dim / wc / 16", "mx = dim / wc / 32", "unexpected long PV shape"),
        ("long_schedule", "batch.rows == 2", "batch.rows == 3", "incorrect long dispatch"),
        (
            "mv",
            "item(a, j), item(v, j)",
            "item(a, j ^ 2), item(v, j ^ 2)",
            "mv FMA operands or order changed",
        ),
    ):
        path = folder / f"{label}.inc"
        actual = path.read_text()
        path.write_text(change(actual, old, new))
        subprocess.run(
            [*compiler, f'-DEXPECTED="{reason}"', "-x", "c++", "-", "-o", str(exe)],
            input=harness,
            text=True,
            check=True,
        )
        subprocess.run([str(exe)], check=True)
        path.write_text(actual)
        print("DETECTED layout mutation", label)


def check_source_mutants(engine, attention, codec):
    block = extract(engine, r"r\.finish\(i, ff, t\);\s+if \(ff && record_features.*?\n *}")
    finish, taps = block.split(";", 1)
    early = change(engine, block, f"{taps}\n{finish};")
    try:
        engine_bindings(early, attention, codec)
    except ValueError as error:
        if "r.finish(i,ff,t);" not in str(error):
            raise
        print("DETECTED DFlash capture before FFN residual and SP")
    else:
        raise ValueError("missed early DFlash feature capture")
    try:
        engine_bindings(engine, attention, change(codec, "__ldcs(hi)", "__ldcs(hi + 1)"))
    except ValueError as error:
        if "unsigned c = Streaming ?" not in str(error):
            raise
        print("DETECTED shifted streaming-load source expression")
    else:
        raise ValueError("missed shifted high-word load")


def check_mutants(folder, reference, ops, attention, codec, engine):
    check_source_mutants(engine, attention, codec)
    # Temporary includes only. First accept a genuine regrouping of the
    # 13 terms per lane, then reject independent changes at disjoint cuts.
    loop = "for (int j = 0; j < ROW; j++)\n        sum +="
    reverse = change(ops, loop, "for (int j = ROW - 1; j >= 0; --j)\n        sum +=")
    check_terms(reference, compile_trace(folder, reverse, attention, codec, engine))
    faults = [
        (
            "embed",
            "if constexpr (EMB)\n        pre_norm(row, gain, out + r, bad);",
            (
                "if constexpr (EMB) for (int j=0; j<ROW; ++j) {"
                "int b=i+j*512; out[r+b]=centered(row[j], 1.f, gain[b]); }"
            ),
        ),
        (
            "residual",
            "row[j] = store_residual(x[r + b], float(x[r + b]) + float(centered(row[j], inv, post[b])));",
            "row[j] = float(x[r + b]) + float(centered(row[j], inv, post[b])); x[r + b] = B(row[j]);",
        ),
        ("sp", "__fsub_rn(row[j], __fmul_rn(alpha, v[b]))", "fmaf(-alpha, v[b], row[j])"),
        ("draft", ": float(x[a]);", ": bf(float(x[a]));"),
        ("rope0", "bf(u * co) + bf(-w * si)", "u * co - w * si"),
        ("gate", "bf(1.f / (1.f + expf(-x)))", "1.f / (1.f + expf(-x))"),
        ("mlp", "bf(x / (1.f + expf(-x)))", "x / (1.f + expf(-x))"),
        ("lm", "bf(tanhf(u))", "tanhf(u)"),
    ]
    for _, old, new in faults:
        ops = change(ops, old, new)
    attention = change(attention, "B(numerator / denom)", "B(float(B(numerator)) / denom)")
    engine = change(engine, "ff && i > 0 && control != 0", "ff && i > 1 && control != 0")
    broken = compile_trace(folder, ops, attention, codec, engine, mutate_schedule=True)
    # A reversed write still contains every term. Only stripe 8 of 17
    # retains its correct destination. The other 16 must be detected.
    lost = {s for s in reference - broken if s.startswith("long.denom ")}
    if lost != {f"long.denom slot{i}(s{i}denom)" for i in range(17) if i != 8}:
        raise ValueError("missed a misplaced denominator stripe")
    print("DETECTED 16 misplaced denominator stripes, unchanged center slot")
    rejected = {key.partition(".")[0] for key in reference - broken}
    expected = {stage for stage, *_ in faults} | {
        "aligned0",
        "aligned255",
        "short",
        "split",
        "swa",
        "long",
        "replay64",
        "full",
        "far64",
        "far_full",
        "stripes64",
        "schedule1_1",
    }
    if {s for s in rejected if s.startswith("stripes")} != {"stripes64"}:
        raise ValueError("the early PV switch must change only the 64-stripe schedule")
    if expected - rejected:
        raise ValueError(f"undetected semantic mutations: {expected - rejected}")
    print("MUTATIONS accepted reversed reduction, rejected", ", ".join(sorted(expected)))
    check_layout_mutants(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="local 5.19.0 modeling_muse_glimmer.py")
    parser.add_argument("--mutations", action="store_true", help="recompile temporary good and bad variants")
    args = parser.parse_args()
    model = oracle.Model(args.upstream)
    print("UPSTREAM Transformers 5.19.0", oracle.DIGEST)
    sources = [
        (ROOT / "cuda" / name).read_text()
        for name in ("ops.cuh", "native_attention.cuh", "codec.cuh", "engine.cu")
    ]
    reference = model.graph()
    scale_bits = prefill.expected(reference)
    with TemporaryDirectory() as tmp:
        actual = compile_trace(Path(tmp), *sources)
        check_terms(reference, actual)
        print("COVER ordered mv FMA chains for 3 widths x 16 row counts x raw/streaming packed weights")
        print("COVER long dispatch, 2 x 64 QK channels and packed/padded Q/K/P/V vector layouts")
        print("COVER 256 stripe schedules and both sides of the 64/65 PV switch")
        print("COVER 32 KiB packed Q/K/V stores and ldmatrix loads, both prefetch directions")
        if args.mutations:
            del actual
            check_mutants(Path(tmp), reference, *sources)
    ieee.lemmas()
    ieee.reduction_indices()
    ieee.fused_indices()
    prefill.peak_order(scale_bits)
    prefill.inactive_packs()
    prefill.aligned_swa()
    prefill.full_stripes()
    prefill.warp_maps()
    ieee.counterexamples()
    print("Checked arithmetic at shared reduction interfaces. Backend and indexing obligations remain.")


if __name__ == "__main__":
    main()
