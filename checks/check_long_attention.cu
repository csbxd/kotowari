// Offline bridge only. Use the production dispatcher without inserting any
// instrumentation in its kernels. Re-run one tile to inspect scratch after PV.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <type_traits>

using B = __nv_bfloat16;
constexpr int A = 2048, V = 101024, H = 6656;
#define BL(expr)                                                                                             \
    do {                                                                                                     \
        auto rc = (expr);                                                                                    \
        if (rc != CUBLAS_STATUS_SUCCESS)                                                                     \
            throw int(rc);                                                                                   \
    } while (0)
#include "native_attention.cuh"

static_assert(native_attn::workspace_bytes == 320 << 20);
static_assert(native_attn::score_capacity == 128 << 20);
static_assert(native_attn::heads == 16 && native_attn::dim == 128 && native_attn::stripe == 4096);

#define LONG_STRINGIFY_(x) #x
#define LONG_STRINGIFY(x) LONG_STRINGIFY_(x)
extern "C" const char *long_source() {
    return LONG_STRINGIFY(LONG_SOURCE);
}

extern "C" int long_forward(const B *q, const B *k, const B *v, B *out, B *work, int t, int past, int path,
                            cudaStream_t stream) {
    using namespace native_attn;
    if (t <= 0 || t > 4096 || past < 8192 || past > (1 << 20) - t)
        return -1;
    if (path == 0) {
        // Neither of these production paths calls cuBLAS.
        if (past < 65536 && t < 256)
            return -2;
        try {
            native_attention(nullptr, q, k, v, out, work, t, past, false, stream);
        } catch (int rc) {
            return -100 - rc;
        }
    } else {
        int n = past + t, stride = ceildiv(n, 16) * 16;
        Batch batch{past, t, stride, false, path == 2};
        if (path == 1 && t <= (n <= 262144 ? 512 : 128))
            prefill::run(q, k, v, out, work, batch, n, stream);
        else if ((path == 2 || path == 3) && past >= 65536 && t <= score_capacity / heads / stride)
            long_attention(q, k, v, out, work, batch, n, stream);
        else
            return -3;
    }
    return int(cudaGetLastError());
}

// Independent WMMA replay, one warp per 16x16 output fragment. QK consumes
// K as column-major K.T, PV consumes V as row-major. No production loaders,
// register permutations, probabilities, reduction code or recorded results.
namespace wmma = nvcuda::wmma;
template <bool QK>
__global__ void fragment_product(const B *lhs, const B *rhs, float *out, int ld, int end, int split) {
    using Layout = std::conditional_t<QK, wmma::col_major, wmma::row_major>;
    int col = blockIdx.x * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    int begin = blockIdx.y * split;
    for (int i = begin; i < min(begin + split, end); i += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, B, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, B, Layout> b;
        wmma::load_matrix_sync(a, lhs + i, QK ? 128 : ld);
        wmma::load_matrix_sync(b, rhs + (QK ? col * 128 + i : i * 128 + col), 128);
        wmma::mma_sync(acc, a, b, acc);
    }
    int width = QK ? ld : 128;
    wmma::store_matrix_sync(out + blockIdx.y * 16 * width + col, acc, width, wmma::mem_row_major);
}

extern "C" int long_product(const B *lhs, const B *rhs, float *out, int ld, int end, int split, int parts,
                            cudaStream_t stream) {
    if (ld <= 0 || ld > (1 << 20) || ld % 16 || end <= 0 || end > ld)
        return -1;
    if (!split) {
        fragment_product<true><<<ld / 16, 32, 0, stream>>>(lhs, rhs, out, ld, 128, 128);
    } else {
        if ((split != 2048 && split != 4096) || parts <= 0 || parts > 512 || end > split * parts)
            return -2;
        fragment_product<false><<<dim3(8, parts), 32, 0, stream>>>(lhs, rhs, out, ld, end, split);
    }
    return int(cudaGetLastError());
}
