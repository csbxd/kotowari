using B = __nv_bfloat16;
constexpr int H = 6656, F = 9984, A = 2048, G = 4352, V = 101024, RING = 2064;

// MuseGlimmerTextRotaryEmbedding(config).inv_freq.view(torch.int32) on CPU,
// Transformers 5.19.0 / PyTorch 2.16.0. Both pow and reciprocal round to FP32.
// Computing them in double and casting once changes 18 of the 64 frequencies.
static constexpr uint32_t ROPE_FREQ_BITS[64] = {
    0x3f800000, 0x3f508ac1, 0x3f29e1c6, 0x3f0a6384, 0x3ee177bc, 0x3eb7ab7d, 0x3e959ee3, 0x3e73c461,
    0x3e4693b0, 0x3e21c3a0, 0x3e03c6a0, 0x3dd6b19c, 0x3daee4ad, 0x3d8e7898, 0x3d681e67, 0x3d3d1684,
    0x3d1a08c8, 0x3cfaf53f, 0x3ccc6f49, 0x3ca68939, 0x3c87a9c3, 0x3c5d06ec, 0x3c340d6d, 0x3c12ac7f,
    0x3beef74f, 0x3bc2aa76, 0x3b9e9402, 0x3b812e35, 0x3b527720, 0x3b2b72dc, 0x3b0baa41, 0x3ae38c10,
    0x3ab95d21, 0x3a970023, 0x3a7603ea, 0x3a486886, 0x3a23418d, 0x3a04fdbf, 0x39d8ac81, 0x39b08199,
    0x398fc8f8, 0x396a426f, 0x393ed4f4, 0x391b7475, 0x38fd45c3, 0x38ce51f5, 0x38a8126b, 0x3888ea0f,
    0x385f10c4, 0x3835b687, 0x381406cb, 0x37f12b80, 0x37c47610, 0x37a00a69, 0x37825f34, 0x37546808,
    0x372d07a7, 0x370cf400, 0x36e5a54d, 0x36bb12c7, 0x369864a7, 0x367848c2, 0x364a41b0, 0x3624c2ff,
};
__constant__ float freq[64];

// A widened BF16 is exact. Keep the reference tensor boundaries even when
// fusing kernels or consuming a GEMM accumulator directly from FP32 scratch.
__device__ __forceinline__ float bf(float x) {
    return float(__float2bfloat16_rn(x));
}
__device__ float bsum(float x) {
    __shared__ float w[32];
    x = warpsum(x);
    if (!(threadIdx.x % 32))
        w[threadIdx.x / 32] = x;
    __syncthreads();
    float a = threadIdx.x % 32 < blockDim.x / 32 ? w[threadIdx.x % 32] : 0;
    a = warpsum(a);
    __syncthreads();
    return a;
}
// ATen CUDA mean multiplies by the FP32 reduction factor. The eps addition
// is a separate operation. pow(x, -0.5) and rsqrt(x) both dispatch to rsqrtf.
template <int N> __device__ __forceinline__ float rms_inv(float sum, float eps) {
    return rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / N), eps));
}
constexpr int ROW = H / 512;
static_assert(H == 512 * ROW);
__device__ __forceinline__ float row_inv(const float (&row)[ROW], float eps, int *bad) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < ROW; j++)
        sum += __fmul_rn(row[j], row[j]);
    float inv = rms_inv<H>(bsum(sum), eps);
    if (!threadIdx.x && bad && !(inv > 0))
        atomicAdd(bad, 1);
    return inv;
}
__device__ __forceinline__ B centered(float x, float inv, B weight) {
    return B(x * inv * (1.f + float(weight)));
}
// Both text and perception embeddings enter layer zero *after* a separate
// unweighted RMSNorm and a BF16 cast. Recompute the mean of those BF16 values.
__device__ __forceinline__ void pre_norm(const float (&row)[ROW], const B *gain, B *out, int *bad) {
    if (!gain)
        return; // The SP projection or the final uncentered norm comes first.
    float inv = row_inv(row, 1.e-5f, bad);
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int b = threadIdx.x + j * 512;
        out[b] = centered(row[j], inv, gain[b]);
    }
}
// One BF16 rounding feeds both the stored skip and the FP32 pre-norm.
__device__ __forceinline__ float store_residual(B &dst, float value) {
    B rounded = __float2bfloat16_rn(value);
    dst = rounded;
    return float(rounded);
}
// Text uses the native BF16 residual. Draft norms still read FP32.
template <bool EMB, class T> __global__ void norm(T *x, B *out, const B *embedding, const B *gain, int *bad) {
    int r = blockIdx.x * H, i = threadIdx.x;
    float row[ROW];
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int a = r + i + j * 512;
        row[j] = EMB ? float(embedding[a]) : float(x[a]);
    }
    float inv = row_inv(row, 1.e-5f, bad);
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int b = i + j * 512;
        if constexpr (EMB) {
            row[j] = store_residual(x[r + b], row[j] * inv);
        } else {
            // The final uncentered norm has a learned gain, with no +1.
            out[r + b] = B(row[j] * inv * float(gain[b]));
        }
    }
    if constexpr (EMB)
        pre_norm(row, gain, out + r, bad);
}
__global__ void vision_input(const B *x, B *out, const B *gain, int *bad = nullptr) {
    int r = blockIdx.x * H;
    float row[ROW];
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int a = r + threadIdx.x + j * 512;
        row[j] = float(x[a]);
    }
    pre_norm(row, gain, out + r, bad);
}
__global__ void residual(B *x, const float *partial, const float *peer, const B *post, const B *pre,
                         B *out, int *bad) {
    int r = blockIdx.x * H, i = threadIdx.x;
    float row[ROW];
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int a = r + i + j * 512;
        // The two FP32 partial dot products belong to one BF16 linear layer.
        row[j] = bf(partial[a] + peer[a]);
    }
    float inv = row_inv(row, 1.e-8f, bad);
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int b = i + j * 512;
        row[j] = store_residual(x[r + b], float(x[r + b]) + float(centered(row[j], inv, post[b])));
    }
    pre_norm(row, pre, out + r, bad);
}
__global__ void preparekv(float *p, B *q, B *k, B *v, int pos, bool local) {
    int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    auto a = p + t * G + h * 128;
    float u = bf(a[i]), w = bf(a[i + 64]);
    float inv = rms_inv<128>(bsum(__fmul_rn(u, u) + __fmul_rn(w, w)), 1.e-5f);
    u = bf(u * inv);
    w = bf(w * inv);
    if (h < 16) {
        u = bf(u * 3.87f);
        w = bf(w * 3.87f);
    }
    auto to = h < 16 ? q + t * A + h * 128 : k + t * 128;
    if (local) {
        float angle = float(pos + t) * freq[i];
        float co = bf(cosf(angle)), si = bf(sinf(angle));
        // The two halves are paired by rotate_half. Each product rounds
        // independently before the sum, including the negated second half.
        to[i] = B(bf(u * co) + bf(-w * si));
        to[i + 64] = B(bf(w * co) + bf(u * si));
    } else {
        to[i] = B(u);
        to[i + 64] = B(w);
    }
    if (h == 16) {
        v[t * 128 + i] = B(a[i + 128]);
        v[t * 128 + i + 64] = B(a[i + 192]);
    }
}
template <bool MLP> __global__ void activation(float *p, B *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int j = MLP ? (i / F) * 2 * F + i % F : (i / A) * G + i % A + A + 256;
    float x = bf(p[j]);
    if constexpr (MLP) {
        float silu = bf(x / (1.f + expf(-x)));
        a[i] = B(silu * bf(p[j + F]));
    } else {
        float gate = bf(1.f / (1.f + expf(-x)));
        a[i] = B(float(a[i]) * gate);
    }
}
__global__ void logits(float *out, int n, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float u = bf(out[i]);
        if (!isfinite(u))
            atomicAdd(bad, 1);
        u = bf(u * 0.19611613513818404f);
        u = bf(u * (1.f / 20.f)); // ATen CUDA division by a CPU scalar
        u = bf(tanhf(u));
        out[i] = bf(u * 20.f);
    }
}

// Layers 1..51 only. Widen the BF16 post-FFN stream for the FP32 projection,
// then restore BF16 before the DFlash tap, next pre-norm or final norm.
__global__ void project(B *x, const float *v, float scale, const B *pre, B *out, int *bad) {
    int r = blockIdx.x * H, i = threadIdx.x;
    float row[ROW], dot = 0;
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int b = i + j * 512;
        row[j] = float(x[r + b]);
        dot = fmaf(row[j], v[b], dot);
    }
    float alpha = bsum(dot) * scale;
#pragma unroll
    for (int j = 0; j < ROW; j++) {
        int b = i + j * 512;
        row[j] = store_residual(x[r + b], __fsub_rn(row[j], __fmul_rn(alpha, v[b])));
    }
    pre_norm(row, pre, out + r, bad);
}
