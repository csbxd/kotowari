// A warp stores 256 BF16 words in a 384-byte body and a 16-bit header.
// Low six bits give the exponent base. Upper bits are zero, a 1-based
// position for one short escape, or a flag and a 9-bit spill record index.
// A matrix outside this format is retained as native BF16.
struct Matrix {
    unsigned char *data;
    int n, k;
    bool packed;
    static constexpr int slots = 512;
    __host__ __device__ static constexpr size_t spill_start(size_t blocks) {
        return (blocks * 386 + 15) & ~size_t(15);
    }
    size_t bytes() const {
        size_t blocks = size_t(n) * k / 256;
        return packed ? spill_start(blocks) + slots * sizeof(uint4) : blocks * 512;
    }
};
// err[0] is the regular overflow/mismatch count, err[1] the per-matrix spill cursor.
// Zero both before loading the first matrix and after a fallback. The successful
// verification launch clears the cursor, so no extra launch or CPU read is needed.
__global__ void encode(const unsigned short *w, unsigned char *dst, int blocks, int *err) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32, i = threadIdx.x % 32;
    if (b >= blocks)
        return;
    unsigned mx = 7, hi[8], lo[2] = {}, cd = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned u = w[b * 256 + i * 8 + j];
        hi[j] = (u >> 8) & 127;
        mx = max(mx, hi[j]);
        lo[j / 4] |= (u & 255) << (8 * (j % 4));
        cd |= (u >> 15) << (3 + 8 * (j % 4) + 4 * (j / 4));
    }
    unsigned base = __reduce_max_sync(0xffffffffu, mx) - 7;
    unsigned n = 0, v = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        cd |= ((hi[j] - base) & 7) << (8 * (j % 4) + 4 * (j / 4));
        if (hi[j] < base) {
            n++;
            v = (hi[j] << 8) | (i * 8 + j);
        }
    }
    unsigned count = __reduce_add_sync(0xffffffffu, n);
    if (base > 63 || count > 7) {
        if (!i)
            atomicAdd(err, 1);
        return;
    }
    unsigned t = base;
    if (count == 1) {
        v = __reduce_or_sync(0xffffffffu, v);
        if ((v >> 8) + 8 >= base)
            t |= ((v & 255) + 1) << 6;
    }
    if (count && t == base) {
        int idx = 0;
        if (!i)
            idx = atomicAdd(err + 1, 1);
        idx = __shfl_sync(0xffffffffu, idx, 0);
        if (idx >= Matrix::slots) {
            if (!i)
                atomicAdd(err, 1);
            return;
        }
        t |= 0x8000u | (idx << 6);
        auto tail = reinterpret_cast<unsigned short *>(dst + Matrix::spill_start(blocks) + idx * 16);
        unsigned cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned mask = __ballot_sync(0xffffffffu, hi[j] < base);
            unsigned at = cnt + __popc(mask & ((1u << i) - 1));
            if (hi[j] < base)
                tail[at + 1] = (hi[j] << 8) | (i * 8 + j);
            cnt += __popc(mask);
        }
        if (!i)
            tail[0] = count;
        // Every uint4 spill load reads all eight entries.
        if (i > count && i < 8)
            tail[i] = 0;
    }
    if (!i)
        reinterpret_cast<unsigned short *>(dst + size_t(blocks) * 384)[b] = t;
    auto d = dst + size_t(b) * 384;
    reinterpret_cast<uint2 *>(d)[i] = {lo[0], lo[1]};
    reinterpret_cast<unsigned *>(d + 256)[i] = cd;
}
__device__ __forceinline__ void patch_spill(uint4 t, unsigned i, unsigned &a, unsigned &h) {
    for (int j = 1; j <= int(t.x & 255); ++j) {
        unsigned v = (j < 2 ? t.x : j < 4 ? t.y : j < 6 ? t.z : t.w) >> ((j & 1) * 16);
        if (((v >> 3) & 31) == i) {
            int shift = (v & 3) * 8;
            unsigned m = 127u << shift, x = ((v >> 8) & 127) << shift;
            if (v & 4)
                h = (h & ~m) | x;
            else
                a = (a & ~m) | x;
        }
    }
}
template <bool Streaming = false>
__device__ __forceinline__ uint4 expand(const unsigned char *src, int blocks, int b, unsigned i) {
    auto d = src + size_t(b) * 384;
    auto *lo = reinterpret_cast<const uint2 *>(d) + i;
    auto *hi = reinterpret_cast<const unsigned *>(d + 256) + i;
    uint2 l = Streaming ? __ldcs(lo) : *lo;
    unsigned c = Streaming ? __ldcs(hi) : *hi;
    unsigned t = reinterpret_cast<const unsigned short *>(src + size_t(blocks) * 384)[b];
    unsigned base = (t & 63) * 0x01010101u;
    unsigned a = ((c & 0x07070707u) + base) | ((c << 4) & 0x80808080u);
    unsigned h = (((c >> 4) & 0x07070707u) + base) | (c & 0x80808080u);
    if (t >= 64) {
        if (t < 0x8000u) {
            // The three-bit residue of a single short escape represents hi+8.
            // Its selected byte is >=8, so this subtract never borrows.
            unsigned pos = (t >> 6) - 1;
            if ((pos >> 3) == i) {
                unsigned bias = 8u << ((pos & 3) * 8);
                if (pos & 4)
                    h -= bias;
                else
                    a -= bias;
            }
        } else {
            auto ext = reinterpret_cast<const uint4 *>(src + Matrix::spill_start(blocks));
            patch_spill(ext[(t >> 6) & 511], i, a, h);
        }
    }
    return make_uint4(__byte_perm(l.x, a, 0x5140), __byte_perm(l.x, a, 0x7362), __byte_perm(l.y, h, 0x5140),
                      __byte_perm(l.y, h, 0x7362));
}
template <bool VERIFY> __global__ void unpack(const unsigned char *src, int blocks, uint4 *w, int *err) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= blocks * 32)
        return;
    uint4 v = expand(src, blocks, tid / 32, tid % 32);
    if constexpr (VERIFY) {
        if (!tid)
            err[1] = 0;
        auto u = w[tid];
        if ((u.x ^ v.x) | (u.y ^ v.y) | (u.z ^ v.z) | (u.w ^ v.w))
            atomicAdd(err, 1);
    } else
        w[tid] = v;
}
__device__ __forceinline__ float item(uint4 v, int j) {
    unsigned x = (j < 2 ? v.x : j < 4 ? v.y : j < 6 ? v.z : v.w);
    return __uint_as_float(j & 1 ? x & 0xffff0000u : x << 16);
}
__device__ __forceinline__ float warpsum(float a) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        a += __shfl_xor_sync(0xffffffff, a, i);
    return a;
}
// Identical reduction order in all narrow cases. One load per 1..16 tokens.
template <int T, bool Pack>
__global__ void __launch_bounds__(128, Pack ? 6 : 1) mv(Matrix w, const uint4 *x, float *y) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= w.n)
        return;
    float sum[T][2] = {};
    int cols = w.k / 256;
#pragma unroll 2
    for (int z = 0; z < cols; z++) {
        int b = row * cols + z;
        uint4 a = Pack ? expand<true>(w.data, w.n * cols, b, lane) : ((const uint4 *)w.data)[b * 32 + lane];
#pragma unroll
        for (int t = 0; t < T; t++) {
            uint4 v = x[(t * cols + z) * 32 + lane];
#pragma unroll
            for (int j = 0; j < 8; j++)
                sum[t][j % 2] = fmaf(item(a, j), item(v, j), sum[t][j % 2]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float r = warpsum(sum[t][0] + sum[t][1]);
        if (!lane)
            y[t * w.n + row] = r;
    }
}
