"""Compare the actual ops.cuh kernels against eager CUDA BF16, bit for bit.

Run python -m checks.native_ops [--full-rope] in the native oracle environment.
--compile-only verifies the CPU inv_freq table and builds all kernel launches
without running GPU code. No model weights, compiler extension or build tree needed.
"""

import argparse
import ctypes as c
import os
from pathlib import Path
import subprocess
import tempfile

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

BF = torch.bfloat16
H, A, F, G = 6656, 2048, 9984, 4352
CONTEXT = 1048576

# Launch the same templates, buffers (including the in-place embedding) and
# block sizes as engine.cu. PyTorch owns the allocations and stream.
SHIMS = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "codec.cuh"
#include "ops.cuh"
extern "C" const uint32_t *table() { return ROPE_FREQ_BITS; }
extern "C" int init_freq(cudaStream_t) {
    return cudaMemcpyToSymbol(freq, ROPE_FREQ_BITS, sizeof(ROPE_FREQ_BITS));
}
extern "C" int check_norm(cudaStream_t s, int t, B *x, B *out, B *gain, int *bad, int mode) {
    if (mode == 0) norm<true><<<t,512,0,s>>>(x, out, out, gain, bad);
    if (mode == 1) vision_input<<<t,512,0,s>>>(x, out, gain, bad);
    if (mode == 2) norm<false><<<t,512,0,s>>>(x, out, nullptr, gain, bad);
    return cudaGetLastError();
}
extern "C" int check_draft_norm(cudaStream_t s, int t, float *x, B *out, B *gain, int *bad) {
    norm<false><<<t,512,0,s>>>(x, out, nullptr, gain, bad);
    return cudaGetLastError();
}
extern "C" int check_residual(cudaStream_t s, int t, B *x, float *a, float *b,
                              B *post, B *pre, B *out, int *bad) {
    residual<<<t,512,0,s>>>(x, a, b, post, pre, out, bad);
    return cudaGetLastError();
}
extern "C" int check_project(cudaStream_t s, int t, B *x, float *v, float scale,
                             B *pre, B *out, int *bad) {
    project<<<t,512,0,s>>>(x, v, scale, pre, out, bad);
    return cudaGetLastError();
}
extern "C" int check_qkv(cudaStream_t s, int t, float *p, B *q, B *k, B *v, int pos, int local) {
    preparekv<<<dim3(t,17),64,0,s>>>(p, q, k, v, pos, local);
    return cudaGetLastError();
}
extern "C" int check_activation(cudaStream_t s, int n, float *p, B *a, int mlp) {
    if (mlp) activation<true><<<(n+255)/256,256,0,s>>>(p, a, n);
    else activation<false><<<(n+255)/256,256,0,s>>>(p, a, n);
    return cudaGetLastError();
}
extern "C" int check_logits(cudaStream_t s, int n, float *p, int *bad) {
    logits<<<(n+255)/256,256,0,s>>>(p, n, bad);
    return cudaGetLastError();
}
"""


def compile_ops(directory):
    folder = Path(directory)
    src, lib = folder / "launch.cu", folder / "launch.so"
    src.write_text(SHIMS)
    subprocess.run([
        os.environ.get("NVCC", "nvcc"), "-std=c++17", "-arch=sm_89", "-O3",
        "-allow-unsupported-compiler", "--expt-relaxed-constexpr", "-shared", "-Xcompiler=-fPIC",
        "-I", str(Path(__file__).resolve().parents[1] / "cuda"), str(src), "-o", str(lib),
    ], check=True)
    return c.CDLL(str(lib))


def launch(lib, name, *args):
    def arg(value):
        if isinstance(value, torch.Tensor):
            if not value.is_cuda or not value.is_contiguous():
                raise ValueError(f"{name} requires contiguous CUDA tensors")
            return c.c_void_p(value.data_ptr())
        return c.c_float(value) if isinstance(value, float) else value

    stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
    code = getattr(lib, name)(stream, *map(arg, args))
    if code:
        raise RuntimeError(f"CUDA error {code} in {name}")


def equal(name, actual, expected):
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(f"{name} shape or dtype mismatch")
    # Compare BF16 residuals and widened final logits as physically stored.
    bits = torch.int32 if actual.dtype == torch.float32 else torch.int16
    a, b = actual.contiguous().view(bits), expected.contiguous().view(bits)
    if not torch.equal(a, b):
        diff = a != b
        idx = tuple(diff.nonzero()[0].tolist())
        raise AssertionError(
            f"{name} {diff.sum().item()}/{a.numel()} differing bit patterns, first at {idx}, "
            f"cuda={actual[idx].item()} reference={expected[idx].item()}"
        )


def norm_cases(lib, cfg, bad):
    t = 192
    # Per row, exactly 32 equal-magnitude nonzeros. All square sums are
    # representable in FP32 even after BF16 rounding (32 * 255**2 < 2**24).
    groups = torch.arange(H) // 32
    mask = torch.arange(t)[:, None] == groups
    signs = mask * (2 * torch.randint(2, (t, H)) - 1).float()

    def rows():
        return signs * torch.exp2(torch.randn(t, 1) * 5 - 4)

    pre, post = [(torch.randn(H // 32)[groups] * 0.5).to(BF) for _ in range(2)]
    post[:32] = 0

    def weighted(layer, gain):
        layer.weight = torch.nn.Parameter(gain, requires_grad=False)
        return layer

    center = muse.MuseGlimmerTextCenteredRMSNorm
    rms = muse.MuseGlimmerRMSNorm
    pre_norm = weighted(center(H, cfg.rms_norm_eps), pre)
    post_norm = weighted(center(H, cfg.post_norm_eps), post)
    last = weighted(rms(H, cfg.rms_norm_eps), pre)
    embed = rows().to(BF)
    expected = rms(eps=cfg.rms_norm_eps, with_scale=False)(embed)
    x, out = torch.empty_like(embed), embed.clone()
    launch(lib, "check_norm", t, x, out, pre, bad, 0)
    equal("embedding", x, expected)
    equal("first pre-norm", out, pre_norm(expected))
    out.zero_()
    launch(lib, "check_norm", t, x, out, pre, bad, 1)
    equal("vision residual", x, expected)
    equal("vision pre-norm", out, pre_norm(expected))

    residual, left, right = rows().to(BF), rows(), rows()
    # This row yields 2.25. Rounding each TP shard early, omitting the
    # linear's BF16 output, or skipping the post-norm cast yields 2.234375.
    # The unrounded sum 2.2421875 must not feed the next pre-norm.
    residual[0, :32] = 0.5
    left[0, :32], right[0, :32] = 0.00015, 0.000025
    x = residual.clone()
    expected = residual + post_norm((left + right).to(BF))
    launch(lib, "check_residual", t, x, left, right, post, pre, out, bad)
    equal("TP + post-norm + residual", x, expected)
    equal("next pre-norm", out, pre_norm(expected))
    launch(lib, "check_norm", t, x, out, pre, bad, 2)
    equal("uncentered final norm", out, last(expected))
    x = residual.clone()
    out.zero_()
    launch(lib, "check_residual", t, x, left, right, post, None, out, bad)
    equal("residual before SP or final norm", x, expected)
    equal("deferred pre-norm", out, torch.zeros_like(out))

    # A single nonzero dot-product term isolates the FP32 projection, scale,
    # subtraction and cast back to BF16. Only two coordinates survive.
    v = torch.zeros(H)
    # Unit vector with a halfway case at x[0] = scale = 1. An FMA would
    # produce 0.498046875 instead of 0.5 after the cast.
    v[0], v[1] = 0.7077969908714294, 0.7064158916473389
    residual.zero_()
    residual[:, 0] = torch.randn(t)
    residual[0, 0] = 1
    for scale in (1.0, 0.75):
        x = residual.clone()
        xf = x.float()
        expected = (xf - ((xf @ v) * scale)[:, None] * v).to(BF)
        launch(lib, "check_project", t, x, v, scale, pre, out, bad)
        equal("SP residual", x, expected)
        equal("SP pre-norm", out, pre_norm(expected))
        x = residual.clone()
        out.zero_()
        launch(lib, "check_project", t, x, v, scale, None, out, bad)
        equal("last SP residual", x, expected)
        equal("deferred SP pre-norm", out, torch.zeros_like(out))
    # One nonzero per row isolates the FP32 draft input from reduction order.
    draft = torch.zeros((t, H))
    draft[:, 0] = torch.linspace(0.0001, 0.001, t)
    gain = torch.ones_like(pre)
    draft_norm = weighted(rms(H, cfg.rms_norm_eps), gain)
    expected = draft_norm(draft).to(BF)
    if torch.equal(expected, draft_norm(draft.to(BF))):
        raise AssertionError("draft fixture does not distinguish FP32 from BF16")
    launch(lib, "check_draft_norm", t, draft, out, gain, bad)
    equal("FP32 draft norm", out, expected)
    print(f"norm, residual, vision, SP and draft exact on {t} rows")


def activation_cases(lib, cfg, bad):
    # Every finite BF16 input plus FP32 midpoints to exercise ties to even.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(BF)
    raw = values[torch.isfinite(values)].float()
    midpoints = (torch.arange(-8192, 8192).float() + 0.5) / 128
    raw = torch.cat((raw, midpoints))
    scores = raw.clone()
    launch(lib, "check_logits", raw.numel(), scores, bad)
    cap = cfg.final_logit_softcapping
    expected = torch.tanh(raw.to(BF) * cfg.output_multiplier / cap) * cap
    equal("lm_head and softcap", scores, expected.float())
    for width, stride in ((F, 2 * F), (A, G)):
        t = (raw.numel() + width - 1) // width
        p = torch.zeros((t, stride))
        gate = torch.nn.functional.pad(raw, (0, t * width - raw.numel())).reshape(t, width)
        other = torch.rand_like(gate) * 2 - 1
        if width == F:
            p[:, :F], p[:, F:] = gate, other
            expected = torch.nn.functional.silu(gate.to(BF)) * other.to(BF)
        else:
            p[:, -A:] = gate
            expected = other.to(BF) * gate.to(BF).sigmoid()
        out = other.to(BF)
        launch(lib, "check_activation", t * width, p, out, int(width == F))
        equal("SiLU" if width == F else "sigmoid", out, expected)
    print(f"SiLU, sigmoid, logits exact on {raw.numel()} inputs each")


def rope_cases(lib, cfg, rope, full):
    t = 4096 if full else 128
    # Every rounded operand is a multiple of 1/256 with magnitude <1.
    # 128 * 255**2 < 2**24, so no reduction order can change the result.
    p = (0.5 + torch.rand(t, G) * 0.49) * (2 * torch.randint(2, (t, G)) - 1)
    rms = muse.MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)
    qkv = p[:, :A + 256].to(BF).view(1, t, 18, 128).transpose(1, 2)
    q = rms(qkv[:, :16]) * cfg.qk_scale_factor
    k = rms(qkv[:, 16:17])
    v = qkv[:, 17]
    out = torch.empty(t, 16, 128, dtype=BF)
    key, value = [torch.empty(t, 128, dtype=BF) for _ in range(2)]
    launch(lib, "init_freq")
    launch(lib, "check_qkv", t, p, out, key, value, 0, 0)
    equal("NoPE Q", out, q[0].transpose(0, 1))
    equal("NoPE K", key, k[0, 0])
    equal("V", value, v[0])
    starts = range(0, CONTEXT, t) if full else (0, 2017, 131061, CONTEXT - t)
    for start in starts:
        cos, sin = rope(q, torch.arange(start, start + t)[None])
        rq, rk = muse.apply_rotary_pos_emb(q, k, cos, sin)
        launch(lib, "check_qkv", t, p, out, key, value, start, 1)
        equal(f"RoPE Q at {start}", out, rq[0].transpose(0, 1))
        equal(f"RoPE K at {start}", key, rk[0, 0])
        equal(f"V at {start}", value, v[0])
    print(f"Q/K/V exact on {len(starts) * t} rotary positions and {t} NoPE positions")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--full-rope", action="store_true")
    args = parser.parse_args()
    cfg = muse.MuseGlimmerTextConfig(rope_parameters={"rope_type": "default", "rope_theta": 500000.0})
    rope = muse.MuseGlimmerTextRotaryEmbedding(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_ops(tmp)
        lib.table.restype = c.POINTER(c.c_int32)
        freq = torch.tensor(lib.table()[:64], dtype=torch.int32).view(torch.float32)
        equal("CPU inv_freq", freq, rope.inv_freq)
        print("sm_89 kernels compiled, CPU rotary frequencies exact (64/64)")
        if args.compile_only:
            return
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(393)
        with torch.device("cuda"):
            bad = torch.zeros(1, dtype=torch.int32)
            norm_cases(lib, cfg, bad)
            activation_cases(lib, cfg, bad)
            rope_cases(lib, cfg, rope, args.full_rope)
            if bad.item():
                raise AssertionError(f"{bad.item()} kernel error(s)")


if __name__ == "__main__":
    main()
