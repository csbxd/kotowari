#pragma once

// Included in native_attn. The long global path materializes only BF16
// logits. It computes the maximum, exponent sum and normalized probabilities
// in separate passes so no tile-local rounding or reweighting is required.
static_assert(heads == 16 && dim == 128 && stripe == 4096 && threads == 256 && lanes == 8);
static_assert(split_size(65537) == 2048);
// One 16x16x16 product on SM89. A is row-major. B is either
// row-major (P @ V) or column-major (Q @ K.T). A lane owns
// two adjacent columns on two rows in each 16x8 MMA.
struct Matrix16 {
    unsigned x[4];
};
struct Accum16 {
    float2 pair[4];
};
template <bool Transpose, bool Packed = false>
__device__ __forceinline__ Matrix16 load16(const unsigned short *m, int ld) {
    unsigned lane = threadIdx.x % 32;
    unsigned s = __cvta_generic_to_shared(m + (lane % 16) * ld + (lane / 16) * 8);
    // Packed panels start at 128-byte boundaries. Their 16-byte vectors are
    // permuted within each half-row by the low three bits of the row index.
    if constexpr (Packed)
        s ^= (lane & 7u) << 4;
    Matrix16 a;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3])
                     : "r"(s)
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3])
                     : "r"(s)
                     : "memory");
    return a;
}
__device__ __forceinline__ void mma16(Accum16 &c, const Matrix16 &a, const Matrix16 &b) {
#pragma unroll
    for (int n = 0; n < 4; n += 2)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c.pair[n].x), "+f"(c.pair[n].y), "+f"(c.pair[n + 1].x), "+f"(c.pair[n + 1].y)
                     : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[n]), "r"(b.x[n + 1]));
}
__device__ __forceinline__ void store16(float *m, int ld, const Accum16 &c) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = lane / 4 + (i % 2) * 8, col = (lane % 4) * 2 + (i / 2) * 8;
        *reinterpret_cast<float2 *>(m + row * ld + col) = c.pair[i];
    }
}

// A query row is a single head. Each tile shares K among whole groups
// of 16 heads. Rows=128 is the larger prefill tile. Step halves its
// shared-memory footprint and leaves the MMA order over dim unchanged.
template <int Rows> struct Shape {
    static_assert(Rows == 16 || Rows == 32 || Rows == 64 || Rows == 128);
    static constexpr int block = Rows == 16 ? 128 : 256;
    static constexpr int keys = Rows == 128 ? 128 : 64;
    static constexpr int step = 64;
    static constexpr int pv_rows = Rows == 128 ? 64 : Rows;
    static constexpr int pv_step = Rows == 128 ? 32 : 64;
};

template <int Rows>
__global__ void score_tile(const B *__restrict__ q, const B *__restrict__ k, B *__restrict__ score,
                           float *__restrict__ partial, Batch batch, int n) {
    constexpr int cta = Shape<Rows>::block, key_tile = Shape<Rows>::keys, step = Shape<Rows>::step;
    constexpr bool packed = Rows != 128;
    constexpr int ld = packed ? step : step + 8, width = key_tile + 8;
    constexpr int wy = Rows == 16 ? 1 : Rows == 128 ? 4 : 2, wx = (cta / 32) / wy;
    constexpr int my = Rows / (wy * 16), mx = key_tile / (wx * 16);
    static_assert(my * wy * 16 == Rows && mx * wx * 16 == key_tile);
    static_assert((Rows + key_tile) * ld >= Rows * width);
    __shared__ __align__(128) unsigned short sm[(Rows + key_tile) * ld];
    int th = threadIdx.x, warp = th / 32, lane = th % 32;
    int row0 = blockIdx.x * Rows, key0 = blockIdx.y * key_tile;
    int m = batch.rows * heads, y = warp / wx * my * 16, x = warp % wx * mx * 16;
    Accum16 c[my][mx]{};
#pragma unroll
    for (int off = 0; off < dim; off += step) {
#pragma unroll
        for (int i = 0; i < (Rows + key_tile) * step / lanes / cta; i++) {
            int t = th + i * cta, r = t / (step / lanes), col = t % (step / lanes) * lanes;
            int row = r < Rows ? row0 + r : key0 + r - Rows;
            bool valid = row < (r < Rows ? m : n);
            const B *src = (r < Rows ? q : k) + (valid ? row : 0) * dim + off + col;
            int dst = packed ? col ^ ((r & 7) * lanes) : col;
            __pipeline_memcpy_async(sm + r * ld + dst, src, 16, valid ? 0 : 16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
#pragma unroll
        for (int d = 0; d < step; d += 16) {
            Matrix16 a[my];
#pragma unroll
            for (int i = 0; i < my; i++)
                a[i] = load16<false, packed>(sm + (y + i * 16) * ld + d, ld);
#pragma unroll
            for (int j = 0; j < mx; j++) {
                Matrix16 b = load16<false, packed>(sm + (Rows + x + j * 16) * ld + d, ld);
                // Swap the two off-diagonal 8x8 quadrants to consume K.T.
                unsigned tmp = b.x[1];
                b.x[1] = b.x[2];
                b.x[2] = tmp;
#pragma unroll
                for (int i = 0; i < my; i++)
                    mma16(c[i][j], a[i], b);
            }
        }
        __syncthreads();
    }
    // Store the rounded BF16 dot. Then regroup into contiguous 8-value
    // packs, apply the second BF16 rounding and emit one peak per key tile.
#pragma unroll
    for (int i = 0; i < my; i++)
#pragma unroll
        for (int j = 0; j < mx; j++)
#pragma unroll
            for (int l = 0; l < 4; l++) {
                int r = y + i * 16 + lane / 4 + l % 2 * 8;
                int col = x + j * 16 + lane % 4 * 2 + l / 2 * 8;
                auto a = c[i][j].pair[l];
                *reinterpret_cast<__nv_bfloat162 *>(sm + r * width + col) = __floats2bfloat162_rn(a.x, a.y);
            }
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < Rows * key_tile / lanes / cta; i++) {
        int t = th + i * cta, r = t / (key_tile / lanes), col = t % (key_tile / lanes) * lanes;
        int row = row0 + r, key = key0 + col;
        // A warp owns two or four rows. A 16-head group never splits a warp.
        if (row >= m)
            return;
        int end = batch.end(row / heads);
        Pack p = read8(reinterpret_cast<B *>(sm + r * width + col));
        float peak = -INFINITY;
#pragma unroll
        for (int l = 0; l < lanes; l++) {
            float f = key + l < end ? scaled(p.x[l]) : -INFINITY;
            p.x[l] = B(f);
            peak = fmaxf(peak, f);
        }
        if (key < batch.stride)
            write8(score + row * batch.stride + key, p);
#pragma unroll
        for (int d = key_tile / lanes / 2; d; d /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        if (!col)
            partial[row * gridDim.y + blockIdx.y] = peak;
    }
}

__global__ void merge_dot_peaks(float2 *stats, const float *partial, int count) {
    int row = blockIdx.x;
    float p = -INFINITY;
    for (int i = threadIdx.x; i < count; i += threads)
        p = fmaxf(p, partial[row * count + i]);
    p = block_reduce<true>(p);
    if (!threadIdx.x)
        stats[row].x = p;
}

__global__ void sum_logits(const B *__restrict__ logits, Batch batch, const float2 *__restrict__ stats,
                           float *__restrict__ part) {
    int row = blockIdx.x;
    // Visit the newest score stripes first. Write to the original stripe
    // indices so merge_stats uses exactly the same FP32 reduction.
    int segment = gridDim.y - 1 - blockIdx.y;
    float peak = stats[row].x, sum = 0;
#pragma unroll
    for (int i = 0; i < stripe / (threads * lanes); ++i) {
        int key = segment * stripe + (i * threads + threadIdx.x) * lanes;
        if (key < batch.stride) {
            Pack p = read8(logits + row * batch.stride + key);
#pragma unroll
            for (int l = 0; l < lanes; ++l)
                sum += weight(float(p.x[l]), peak);
        }
    }
    sum = block_reduce<false>(sum);
    if (!threadIdx.x)
        part[row * gridDim.y + segment] = sum;
}

// Emit FP32 partials. Each 16x16 MMA sees BF16 probabilities after
// global normalization. Skip whole masked tiles to keep the exact same
// operation sequence as single-row decoding at a 16-key boundary.
template <int Tile>
__global__ void value_tile(const B *__restrict__ score, const B *__restrict__ v,
                           const float2 *__restrict__ stats, float *__restrict__ part, Batch batch, int n) {
    constexpr int Rows = Shape<Tile>::pv_rows, Step = Shape<Tile>::pv_step, cta = Shape<Tile>::block;
    constexpr int dcols = dim / lanes, pcols = Step / lanes;
    constexpr bool packed = Tile != 128;
    constexpr int py = packed ? Step : Step + 8, vy = packed ? dim : dim + 8;
    constexpr int wc = 4;
    constexpr int my = Rows <= 32 ? 1 : 2, mx = dim / wc / 16;
    constexpr int items = Rows * pcols / cta;
    static_assert(Rows == 16 || Rows == 32 || Rows == 64);
    static_assert((Rows / (16 * my)) * wc == cta / 32);
    static_assert((Rows * pcols) % cta == 0 && (Step * dcols) % cta == 0);
    __shared__ __align__(128) unsigned short sp[Rows][py], sv[Step][vy];
    int th = threadIdx.x, warp_id = th / 32, m = batch.rows * heads;
    int value_split = batch.narrow ? split_size(batch.past + 1) : stripe;
    int row0 = blockIdx.x * Rows, key0 = blockIdx.y * value_split;
    int y = warp_id / wc * my * 16, x = warp_id % wc * mx * 16;
    int key_end = min(key0 + value_split, n);
    Accum16 c[my][mx]{};
    float2 stat[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int row = row0 + (th + i * cta) / pcols;
        stat[i] = row < m ? stats[row] : make_float2(0.f, 1.f);
    }
    for (int key = key0; key < key_end; key += Step) {
#pragma unroll
        for (int i = 0; i < Step * dcols / cta; ++i) {
            int t = th + i * cta, r = t / dcols, col = t % dcols * lanes;
            int src = key + r < n ? key + r : 0;
            int dst = packed ? col ^ ((r & 7) * lanes) : col;
            __pipeline_memcpy_async(&sv[r][dst], v + src * dim + col, 16, key + r < n ? 0 : 16);
        }
        __pipeline_commit();
#pragma unroll
        for (int i = 0; i < items; ++i) {
            int t = th + i * cta, r = t / pcols, col = t % pcols * lanes;
            int row = row0 + r, k = key + col;
            Pack p{};
            if (row < m && k < batch.stride) {
                Pack a = read8(score + row * batch.stride + k);
#pragma unroll
                for (int l = 0; l < lanes; ++l)
                    p.x[l] = probability(weight(float(a.x[l]), stat[i].x), stat[i].y);
            }
            int dst = packed ? col ^ ((r & 7) * lanes) : col;
            write8(reinterpret_cast<B *>(&sp[r][dst]), p);
        }
        __pipeline_wait_prior(0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < Step; k += 16) {
            Matrix16 a[my];
#pragma unroll
            for (int i = 0; i < my; ++i)
                a[i] = load16<false, packed>(&sp[y + i * 16][k], py);
#pragma unroll
            for (int j = 0; j < mx; ++j) {
                Matrix16 b = load16<true, packed>(&sv[k][x + j * 16], vy);
#pragma unroll
                for (int i = 0; i < my; ++i)
                    if (key + k < batch.end((row0 + y) / heads + i))
                        mma16(c[i][j], a[i], b);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < my; ++i) {
        int row = row0 + y + 16 * i;
        if (row < m)
#pragma unroll
            for (int j = 0; j < mx; ++j)
                store16(part + (blockIdx.y * m + row) * dim + x + j * 16, dim, c[i][j]);
    }
}

template <int Rows>
inline void run_long(const B *q, const B *k, const B *v, B *out, B *score, Batch batch, int n,
                     cudaStream_t s) {
    constexpr int cta = Shape<Rows>::block;
    int m = batch.rows * heads, segments = batch.stripes();
    // Peaks and sums die before PV partials are written. Global row
    // statistics remain live just past the FP32 partials until PV completes.
    float *part = reinterpret_cast<float *>(score + score_capacity);
    int split = batch.narrow ? split_size(batch.past + 1) : stripe;
    int parts = ceildiv(n, split);
    float2 *stats = reinterpret_cast<float2 *>(part + m * parts * dim);
    int nt = ceildiv(n, Shape<Rows>::keys);
    score_tile<Rows><<<dim3(ceildiv(m, Rows), nt), cta, 0, s>>>(q, k, score, part, batch, n);
    merge_dot_peaks<<<m, threads, 0, s>>>(stats, part, nt);
    sum_logits<<<dim3(m, segments), threads, 0, s>>>(score, batch, stats, part);
    merge_stats<false><<<m, threads, 0, s>>>(stats, part, segments);
    value_tile<Rows>
        <<<dim3(ceildiv(m, Shape<Rows>::pv_rows), parts), cta, 0, s>>>(score, v, stats, part, batch, n);
    merge_values<<<m * dim / 256, 256, 0, s>>>(out, part, batch, parts);
}

inline void long_attention(const B *q, const B *k, const B *v, B *out, B *score, Batch batch, int n,
                           cudaStream_t s) {
    if (!batch.narrow)
        return run_long<128>(q, k, v, out, score, batch, n, s);
    if (batch.rows == 1)
        return run_long<16>(q, k, v, out, score, batch, n, s);
    if (batch.rows == 2)
        return run_long<32>(q, k, v, out, score, batch, n, s);
    run_long<64>(q, k, v, out, score, batch, n, s);
}
