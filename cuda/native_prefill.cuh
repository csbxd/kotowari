#pragma once

namespace prefill {
enum Stage { PeakOnly, Denominator, Output };
constexpr int ld = dim + 8;
// The FP32 PV partials and two row statistics coexist in the unpack buffer.
static_assert(workspace_bytes >= sizeof(float) * 512 * heads * (64 * dim + 2));
static_assert(workspace_bytes >= sizeof(float) * 128 * heads * (256 * dim + 2));

// A warp owns all 16 heads of a token. Query fragments stay live for
// the entire split. No logit or probability leaves a register.
template <int Rows, int Keys, bool Values>
__device__ __forceinline__ void panel(unsigned short *sm, const B *k, const B *v, int base, int n) {
    constexpr int cta = 2 * Rows;
    constexpr int vectors = Keys * (dim / lanes);
    static_assert(vectors % cta == 0);
#pragma unroll
    for (int i = 0; i < vectors / cta; ++i) {
        int t = i * cta + threadIdx.x, r = t / (dim / lanes), col = t % (dim / lanes) * lanes;
        bool valid = base + r < n;
        int off = (valid ? base + r : 0) * dim + col;
        __pipeline_memcpy_async(sm + r * ld + col, k + off, 16, valid ? 0 : 16);
        if constexpr (Values)
            __pipeline_memcpy_async(sm + (Keys + r) * ld + col, v + off, 16, valid ? 0 : 16);
    }
    __pipeline_commit();
}

template <Stage Mode, int Rows, int Step>
__global__ void stream(const B *__restrict__ q, const B *__restrict__ k, const B *__restrict__ v,
                       const float2 *__restrict__ stats, float *__restrict__ part, Batch batch, int n) {
    constexpr bool output = Mode == Output;
    constexpr int rows_per_buffer = Step * (output ? 2 : 1);
    constexpr int sm_rows = 2 * rows_per_buffer >= Rows ? 2 * rows_per_buffer : Rows;
    constexpr int tiles = Step / 16;
    static_assert(Step % 16 == 0 && stripe % Step == 0);
    __shared__ __align__(32) unsigned short sm[sm_rows * ld];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int m = batch.rows * heads, row_base = blockIdx.x * Rows, row = row_base + warp * heads;
    int key0 = blockIdx.y * stripe, key_end = min(key0 + stripe, n);
    int valid_end = batch.end(row / heads);
    // Stage Q once, reusing the double-buffered KV space.
    panel<Rows, Rows, false>(sm, q, nullptr, row_base, m);
    __pipeline_wait_prior(0);
    __syncthreads();
    Matrix16 query[dim / 16];
#pragma unroll
    for (int d = 0; d < dim / 16; ++d)
        query[d] = load16<false>(sm + warp * heads * ld + d * 16, ld);
    __syncthreads();
    panel<Rows, Step, output>(sm, k, v, key0, n);
    Accum16 result[dim / 16]{};
    float r[2]{}, peak[2]{}, denom[2]{};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int h = row + lane / 4 + 8 * i;
        if constexpr (Mode == PeakOnly)
            r[i] = -INFINITY;
        if constexpr (Mode != PeakOnly)
            peak[i] = row < m ? stats[h].x : 0.f;
        if constexpr (Mode == Output)
            denom[i] = row < m ? stats[h].y : 1.f;
    }

    for (int key = key0; key < key_end; key += Step) {
        int cur = ((key - key0) / Step) & 1;
        auto *buf = sm + cur * rows_per_buffer * ld;
        // Current data are ready before any warp consumes them.
        // The same barrier protects reuse of the other buffer.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (key + Step < key_end)
            panel<Rows, Step, output>(sm + (1 - cur) * rows_per_buffer * ld, k, v, key + Step, n);

        Accum16 dot[tiles]{};
#pragma unroll
        for (int d = 0; d < dim / 16; ++d) {
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
                Matrix16 b = load16<false>(buf + t * 16 * ld + d * 16, ld);
                unsigned tmp = b.x[1];
                b.x[1] = b.x[2];
                b.x[2] = tmp;
                mma16(dot[t], query[d], b);
            }
        }

        if (key + Step > valid_end) {
#pragma unroll
            for (int t = 0; t < tiles; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int kk = key + t * 16 + (lane % 4) * 2 + (j / 2) * 8;
                    if (kk >= valid_end)
                        dot[t].pair[j].x = -INFINITY;
                    if (kk + 1 >= valid_end)
                        dot[t].pair[j].y = -INFINITY;
                }
        }

#pragma unroll
        for (int t = 0; t < tiles; ++t) {
            Matrix16 prob;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = j % 2;
                float2 a = dot[t].pair[j];
                B u = B(a.x), w = B(a.y);
                if constexpr (Mode == PeakOnly) {
                    // Positive scaling and its BF16 rounding are monotone.
                    r[i] = fmaxf(r[i], fmaxf(float(u), float(w)));
                } else {
                    float x = weight(scaled(u), peak[i]), y = weight(scaled(w), peak[i]);
                    if constexpr (Mode == Denominator)
                        r[i] += x + y;
                    else {
                        unsigned lo = __bfloat16_as_ushort(probability(x, denom[i]));
                        unsigned hi = __bfloat16_as_ushort(probability(y, denom[i]));
                        prob.x[j] = lo | (hi << 16);
                    }
                }
            }
            if constexpr (output) {
                if (key + t * 16 < valid_end) {
#pragma unroll
                    for (int j = 0; j < dim / 16; ++j) {
                        Matrix16 b = load16<true>(buf + (Step + t * 16) * ld + j * 16, ld);
                        mma16(result[j], prob, b);
                    }
                }
            }
        }
    }
    if (row >= m)
        return;
    if constexpr (output) {
#pragma unroll
        for (int j = 0; j < dim / 16; ++j)
            store16(part + (blockIdx.y * m + row) * dim + j * 16, dim, result[j]);
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float x = r[i];
#pragma unroll
            for (int d = 2; d; d /= 2)
                x = combine<Mode == PeakOnly>(x, __shfl_xor_sync(0xffffffff, x, d));
            if constexpr (Mode == PeakOnly)
                x = scaled(B(x));
            if (lane % 4 == 0)
                part[(row + lane / 4 + i * 8) * gridDim.y + blockIdx.y] = x;
        }
    }
}

inline void run(const B *q, const B *k, const B *v, B *out, B *scratch, Batch batch, int n, cudaStream_t s) {
    constexpr int StatsRows = 128, StatsStep = 64, ValueRows = 64, ValueStep = 32;
    int m = batch.rows * heads, segments = batch.stripes();
    float *part = reinterpret_cast<float *>(scratch);
    float2 *stats = reinterpret_cast<float2 *>(part + m * segments * dim);
    dim3 rg(ceildiv(m, StatsRows), segments);
    dim3 vg(ceildiv(m, ValueRows), segments);
    stream<PeakOnly, StatsRows, StatsStep><<<rg, 2 * StatsRows, 0, s>>>(q, k, v, nullptr, part, batch, n);
    merge_stats<true><<<m, threads, 0, s>>>(stats, part, segments);
    stream<Denominator, StatsRows, StatsStep><<<rg, 2 * StatsRows, 0, s>>>(q, k, v, stats, part, batch, n);
    merge_stats<false><<<m, threads, 0, s>>>(stats, part, segments);
    stream<Output, ValueRows, ValueStep><<<vg, 2 * ValueRows, 0, s>>>(q, k, v, stats, part, batch, n);
    merge_values<<<m * dim / 256, 256, 0, s>>>(out, part, batch, segments);
}
} // namespace prefill
