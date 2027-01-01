#pragma once

#include <mma.h>
#include <cuda_pipeline.h>

// MuseGlimmerTextAttention.eager_attention_forward, one rank's 16 query
// heads and one shared KV head. Neither the pre-softmax dot nor the final
// normalized probability may be left in FP32 when passed to the next op.
namespace native_attn {
namespace warp = nvcuda::wmma;
constexpr int heads = 16, dim = 128, window = 2048;
constexpr int stripe = 4096, threads = 256, lanes = 8;
constexpr int score_capacity = 128 << 20; // BF16 elements
constexpr int workspace_bytes = 320 << 20;

__device__ __forceinline__ float scaled(B dot) {
    return float(B(float(dot) * 0.08838834764831845f)); // FP32(128 ** -0.5)
}
__device__ __forceinline__ float weight(float score, float peak) {
    return expf(score - peak);
}
__device__ __forceinline__ B probability(float numerator, float denom) {
    return B(numerator / denom);
}

__host__ __device__ constexpr int ceildiv(int n, int d) {
    return (n + d - 1) / d;
}
__host__ __device__ constexpr int first_key(bool local, int end) {
    return local && end > window ? end - window : 0;
}

// For narrow queries, pack each row relative to its own first visible key.
// This removes any dependence on the number of tentative rows in the block.
// Wide queries use the same contiguous KV slice for the two cuBLAS GEMMs.
struct Batch {
    int past, rows, stride;
    bool local, narrow;
    __host__ __device__ int end(int j) const { return past + j + 1; }
    __host__ __device__ int offset(int j) const { return narrow ? first_key(local, end(j)) : 0; }
    __host__ __device__ int length(int j) const { return end(j) - offset(j); }
    __device__ int begin(int j) const { return first_key(local, end(j)) - offset(j); }
    __host__ __device__ int stripes() const { return ceildiv(stride, stripe); }
};

struct alignas(16) Pack {
    B x[lanes];
};
__device__ __forceinline__ Pack read8(const B *x) {
    return *reinterpret_cast<const Pack *>(x);
}
__device__ __forceinline__ void write8(B *x, Pack v) {
    *reinterpret_cast<Pack *>(x) = v;
}

template <bool Max> __device__ __forceinline__ float combine(float a, float b) {
    return Max ? fmaxf(a, b) : a + b;
}
template <bool Max> __device__ __forceinline__ float block_reduce(float x) {
    __shared__ float tmp[threads / 32];
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
#pragma unroll
    for (int d = 16; d; d /= 2)
        x = combine<Max>(x, __shfl_xor_sync(0xffffffff, x, d));
    if (!lane)
        tmp[w] = x;
    __syncthreads();
    x = lane < threads / 32 ? tmp[lane] : (Max ? -INFINITY : 0.f);
#pragma unroll
    for (int d = threads / 64; d; d /= 2)
        x = combine<Max>(x, __shfl_xor_sync(0xffffffff, x, d));
    // Broadcast the total to lanes outside the first group as well.
    return __shfl_sync(0xffffffff, x, 0);
}

enum Pass { All, Peak, Sum, Normalize };
// Short rows stay in registers. A long row uses the *global* maximum for
// every expf and the *global* sum for every division. In particular, never
// round a rescaled or unnormalized per-stripe probability to BF16.
template <Pass pass, bool SkipEmpty = false>
__global__ void softmax(B *score, Batch batch, float2 *stats, float *part) {
    static_assert(!SkipEmpty || pass == All);
    constexpr int steps = stripe / (threads * lanes);
    int row = blockIdx.x, j = row / heads, base = blockIdx.y * stripe;
    int start = batch.begin(j), end = batch.length(j);
    B *data = score + row * batch.stride;
    float a[steps][lanes], peak = -INFINITY, sum = 0;
    bool active[steps];
#pragma unroll
    for (int i = 0; i < steps; i++) {
        int off = base + (i * threads + threadIdx.x) * lanes;
        // A disjoint pack only contributes -inf to max and +0 to the sum.
        // Still write all its BF16 zeros for the dense PV operand.
        active[i] = !SkipEmpty || (off < end && off + lanes > start);
        if (!active[i])
            continue;
        Pack v{};
        if (off + lanes <= end && off + lanes > start)
            v = read8(data + off);
        else if (off < end && off + lanes > end) {
#pragma unroll
            for (int l = 0; l < lanes; l++)
                if (off + l < end)
                    v.x[l] = data[off + l];
        }
#pragma unroll
        for (int l = 0; l < lanes; l++) {
            float f = off + l >= start && off + l < end ? scaled(v.x[l]) : -INFINITY;
            a[i][l] = f;
            if constexpr (pass == Peak || pass == All)
                peak = fmaxf(peak, f);
        }
    }
    if constexpr (pass == Peak || pass == All)
        peak = block_reduce<true>(peak);
    else
        peak = stats[row].x;
    if constexpr (pass == Peak) {
        if (!threadIdx.x)
            part[row * batch.stripes() + blockIdx.y] = peak;
    } else {
#pragma unroll
        for (int i = 0; i < steps; i++) {
            if (!active[i])
                continue;
#pragma unroll
            for (int l = 0; l < lanes; l++) {
                a[i][l] = weight(a[i][l], peak);
                if constexpr (pass != Normalize)
                    sum += a[i][l];
            }
        }
        if constexpr (pass == Normalize)
            sum = stats[row].y;
        else
            sum = block_reduce<false>(sum);
        if constexpr (pass == Sum) {
            if (!threadIdx.x)
                part[row * batch.stripes() + blockIdx.y] = sum;
        } else {
#pragma unroll
            for (int i = 0; i < steps; i++) {
                int off = base + (i * threads + threadIdx.x) * lanes;
                if (off < batch.stride) {
                    Pack v;
#pragma unroll
                    for (int l = 0; l < lanes; l++)
                        v.x[l] = active[i] ? probability(a[i][l], sum) : B(0.f);
                    write8(data + off, v);
                }
            }
        }
    }
}

template <bool Max> __global__ void merge_stats(float2 *stats, const float *part, int count) {
    int row = blockIdx.x, i = threadIdx.x;
    float x = i < count ? part[row * count + i] : (Max ? -INFINITY : 0.f);
    x = block_reduce<Max>(x);
    if (i == 0) {
        if (Max)
            stats[row].x = x;
        else
            stats[row].y = x;
    }
}

// Narrow verification. Every warp does exactly the same 16x16 BF16 MMA
// sequence for a particular row as it would in single-token decoding. Only
// the last incomplete tile needs staging to avoid reading beyond the KV.
using MatrixA = warp::fragment<warp::matrix_a, 16, 16, 16, B, warp::row_major>;
template <class Layout> using MatrixB = warp::fragment<warp::matrix_b, 16, 16, 16, B, Layout>;
using Accum = warp::fragment<warp::accumulator, 16, 16, 16, float>;

template <class Layout>
__device__ __forceinline__ void load_kv(MatrixB<Layout> &b, const B *src, int n, B *tmp) {
    if (n >= 16) {
        warp::load_matrix_sync(b, src, dim);
    } else {
        int i = threadIdx.x % 32, r = i / 2, col = i % 2 * lanes;
        write8(tmp + i * lanes, r < n ? read8(src + r * dim + col) : Pack{});
        __syncwarp();
        warp::load_matrix_sync(b, tmp, 16);
        __syncwarp();
    }
}

__global__ void dot_narrow(const B *q, const B *k, B *score, Batch batch) {
    __shared__ __align__(32) float tile[4][16 * 16];
    int j = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int key = (blockIdx.y * 4 + w) * 16, n = batch.length(j) - key;
    if (n <= 0)
        return;
    const B *src = k + (batch.offset(j) + key) * dim;
    Accum c;
    warp::fill_fragment(c, 0.f);
#pragma unroll
    for (int d = 0; d < dim; d += 16) {
        MatrixA a;
        MatrixB<warp::col_major> b;
        warp::load_matrix_sync(a, q + j * heads * dim + d, dim);
        load_kv<warp::col_major>(b, src + d, n, reinterpret_cast<B *>(tile[w]));
        warp::mma_sync(c, a, b, c);
    }
    warp::store_matrix_sync(tile[w], c, 16, warp::mem_row_major);
    __syncwarp();
    Pack out;
#pragma unroll
    for (int i = 0; i < lanes; i++)
        out.x[i] = B(tile[w][lane * lanes + i]);
    write8(score + (j * heads + lane / 2) * batch.stride + key + lane % 2 * lanes, out);
}

__host__ __device__ constexpr int split_size(int n) {
    return n <= 8192 ? 128 : n <= 65536 ? 512 : 2048;
}

__global__ void value_narrow(const B *prob, const B *v, float *out, Batch batch) {
    __shared__ __align__(32) unsigned short tmp[8][16 * 16];
    int j = blockIdx.x, col = threadIdx.x / 32 * 16;
    int n = batch.length(j), split = split_size(n), start = blockIdx.y * split;
    if (start >= n)
        return;
    int end = min(start + split, n);
    Accum c;
    warp::fill_fragment(c, 0.f);
    for (int key = start; key < end; key += 16) {
        MatrixA a;
        MatrixB<warp::row_major> b;
        warp::load_matrix_sync(a, prob + j * heads * batch.stride + key, batch.stride);
        load_kv<warp::row_major>(b, v + (batch.offset(j) + key) * dim + col, n - key,
                                 reinterpret_cast<B *>(tmp[col / 16]));
        warp::mma_sync(c, a, b, c);
    }
    warp::store_matrix_sync(out + (blockIdx.y * batch.rows + j) * heads * dim + col, c, dim,
                            warp::mem_row_major);
}

__global__ void merge_values(B *out, const float *part, Batch batch, int parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = i / (heads * dim), stride = batch.rows * heads * dim;
    if (batch.narrow) {
        int n = batch.length(j);
        parts = ceildiv(n, split_size(n));
    }
    float z = 0;
    for (int p = 0; p < parts; p++)
        z += part[p * stride + i];
    out[i] = B(z);
}

#include "native_long.cuh"
#include "native_prefill.cuh"

inline void run(cublasHandle_t handle, const B *q, const B *k, const B *v, B *out, B *score, Batch batch,
                int n, cudaStream_t s) {
    int m = batch.rows * heads, ld = batch.stride, segments = batch.stripes();
    // Above this boundary every narrow row uses 2048-key PV splits,
    // including a row reached individually from a block that straddles it.
    if (!batch.local && batch.past >= 65536)
        return long_attention(q, k, v, out, score, batch, n, s);
    const float one = 1.f, zero = 0.f;
    if (batch.narrow)
        dot_narrow<<<dim3(batch.rows, ceildiv(ld, 64)), 128, 0, s>>>(q, k, score, batch);
    else
        BL(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, dim, &one, k, CUDA_R_16BF, dim, q,
                        CUDA_R_16BF, dim, &zero, score, CUDA_R_16BF, ld, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
    float *part = reinterpret_cast<float *>(score + score_capacity);
    if (segments == 1 && batch.local && !batch.narrow) {
        softmax<All, true><<<m, threads, 0, s>>>(score, batch, nullptr, nullptr);
    } else if (segments == 1) {
        softmax<All><<<m, threads, 0, s>>>(score, batch, nullptr, nullptr);
    } else {
        float2 *stats = reinterpret_cast<float2 *>(part + m * segments);
        dim3 grid(m, segments);
        softmax<Peak><<<grid, threads, 0, s>>>(score, batch, stats, part);
        merge_stats<true><<<m, threads, 0, s>>>(stats, part, segments);
        softmax<Sum><<<grid, threads, 0, s>>>(score, batch, stats, part);
        merge_stats<false><<<m, threads, 0, s>>>(stats, part, segments);
        softmax<Normalize><<<grid, threads, 0, s>>>(score, batch, stats, part);
    }

    // Split the long reduction explicitly. Each partial and its merge stay
    // FP32. Serial 1M-element dot products also starve the device of CTAs.
    int parts = segments;
    if (batch.narrow) {
        parts = 0;
        for (int j = 0; j < batch.rows; j++) {
            int len = batch.length(j);
            parts = std::max(parts, ceildiv(len, split_size(len)));
        }
        value_narrow<<<dim3(batch.rows, parts), 256, 0, s>>>(score, v, part, batch);
    } else {
        if (parts == 1) {
            BL(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, m, n, &one, v, CUDA_R_16BF, dim, score,
                            CUDA_R_16BF, ld, &zero, out, CUDA_R_16BF, dim, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
            return;
        }
        int full = n / stripe, tail = n % stripe;
        BL(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, m, stripe, &one, v, CUDA_R_16BF,
                                      dim, stripe * dim, score, CUDA_R_16BF, ld, stripe, &zero, part,
                                      CUDA_R_32F, dim, m * dim, full, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT));
        if (tail)
            BL(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, m, tail, &one, v + full * stripe * dim,
                            CUDA_R_16BF, dim, score + full * stripe, CUDA_R_16BF, ld, &zero,
                            part + full * m * dim, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    merge_values<<<m * dim / 256, 256, 0, s>>>(out, part, batch, parts);
}
} // namespace native_attn

// Called between the two rank-local GEMMs, on the same stream. Reuse the
// unpack buffer for scores and then statistics / FP32 PV partials in turn.
inline void native_attention(cublasHandle_t handle, const B *q, const B *k, const B *v, B *out, B *work,
                             int t, int past, bool local, cudaStream_t s) {
    using namespace native_attn;
    static_assert(size_t(V / 4) * H * sizeof(B) >= workspace_bytes);
    static_assert(A == heads * dim);
    // At short contexts only a wide batch keeps all SMs busy on the three passes.
    // Through 262144 keys, four times as many queries fit the same PV workspace.
    if (!local && ((t >= 256 && past >= 8192) || (t >= 64 && past >= 65536))) {
        int tile = past + t <= 262144 ? 512 : 128;
        for (int u = 0; u < t; u += tile) {
            int rows = std::min(t - u, tile), n = past + u + rows;
            Batch batch{past + u, rows, ceildiv(n, 16) * 16, false, false};
            prefill::run(q + u * A, k, v, out + u * A, work, batch, n, s);
        }
        return;
    }
    bool narrow = t <= 16;
    int limit = local ? window + 256 : past + t;
    int tile = std::min(256, score_capacity / (heads * ceildiv(limit, 16) * 16));
    for (int u = 0; u < t; u += tile) {
        int rows = std::min(t - u, tile), start = past + u;
        int skip = first_key(local, start + 1);
        int n = start + rows - skip;
        int ld = ceildiv(narrow && local ? std::min(n, window) : n, 16) * 16;
        Batch batch{start - skip, rows, ld, local, narrow};
        // A full SWA tile spans 2047 past and 256 current keys. Use the
        // aligned GEMMs only if the next KV row is already in this chunk.
        // Batch::length excludes that extra column from every softmax.
        if (local && !narrow && n == 2303 && skip + ld <= past + t)
            n = ld;
        run(handle, q + u * A, k + skip * dim, v + skip * dim, out + u * A, work, batch, n, s);
    }
}
