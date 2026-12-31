// One warp owns 256 adjacent BF16 words. Keep all low bytes and sign bits,
// encode the upper seven exponent bits as 3-bit offsets plus up to 7 escapes.
// Separate trailer array keeps each data plane 128-byte aligned.
struct Matrix {
    unsigned char *data;
    int n, k;
    bool packed;
    size_t bytes() const { return size_t(n) * k / 256 * (packed ? 400 : 512); }
};
__global__ void encode(const unsigned short *w, unsigned char *dst, int blocks, int *err) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32, i = threadIdx.x % 32;
    if (b >= blocks)
        return;
    int mx = 7;
    unsigned lo[2] = {}, cd = 0, hi[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned u = w[b * 256 + i * 8 + j];
        hi[j] = (u >> 8) & 127;
        mx = max(mx, int(hi[j]));
        lo[j / 4] |= (u & 255) << (8 * (j % 4));
        cd |= (u >> 15) << (3 + 8 * (j % 4) + 4 * (j / 4));
    }
    int base = __reduce_max_sync(0xffffffff, mx) - 7;
    auto tail = (unsigned short *)(dst + size_t(blocks) * 384 + b * 16);
    int cnt = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned mask = __ballot_sync(0xffffffff, hi[j] < base);
        int at = cnt + __popc(mask & ((1u << i) - 1));
        if (hi[j] < base && at < 7)
            tail[at + 1] = (hi[j] << 8) | (i * 8 + j);
        cnt += __popc(mask);
        cd |= ((hi[j] - base) & 7) << (8 * (j % 4) + 4 * (j / 4));
    }
    if (!i) {
        if (cnt > 7)
            atomicAdd(err, 1);
        tail[0] = base + (min(cnt, 7) << 8);
    }
    auto d = dst + b * 384;
    ((uint2 *)d)[i] = make_uint2(lo[0], lo[1]);
    ((unsigned *)(d + 256))[i] = cd;
}
__device__ __forceinline__ uint4 expand(const unsigned char *src, int blocks, int b, int i) {
    auto d = src + size_t(b) * 384;
    uint2 l = ((const uint2 *)d)[i];
    unsigned c = ((const unsigned *)(d + 256))[i];
    uint4 t = ((const uint4 *)(src + size_t(blocks) * 384))[b];
    unsigned base = (t.x & 255) * 0x01010101u;
    unsigned a = ((c & 0x07070707u) + base) | ((c << 4) & 0x80808080u);
    unsigned h = (((c >> 4) & 0x07070707u) + base) | (c & 0x80808080u);
    for (int j = 1; j <= int((t.x >> 8) & 255); j++) {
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
    return make_uint4(__byte_perm(l.x, a, 0x5140), __byte_perm(l.x, a, 0x7362), __byte_perm(l.y, h, 0x5140),
                      __byte_perm(l.y, h, 0x7362));
}
template <bool VERIFY> __global__ void unpack(const unsigned char *src, int blocks, uint4 *w, int *err) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= blocks * 32)
        return;
    uint4 v = expand(src, blocks, tid / 32, tid % 32);
    if constexpr (VERIFY) {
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
template <int T, bool Pack> __global__ void mv(Matrix w, const uint4 *x, float *y) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= w.n)
        return;
    float sum[T][2] = {};
    int cols = w.k / 256;
#pragma unroll 2
    for (int z = 0; z < cols; z++) {
        int b = row * cols + z;
        uint4 a = Pack ? expand(w.data, w.n * cols, b, lane) : ((const uint4 *)w.data)[b * 32 + lane];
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
