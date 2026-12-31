#define FLASHATTENTION_DISABLE_DROPOUT
#include "flash.h"
#include "flash_fwd_kernel.h"
using namespace FLASH_NAMESPACE;
template <int M, int N, bool Local, bool Aligned>
__global__ void forward(const __grid_constant__ Flash_fwd_params p) {
    using T = Flash_fwd_kernel_traits<128, M, N, 4, false, false, cutlass::bfloat16_t>;
    compute_attn<T, false, !Local, Local, false, Aligned, true, false, false>(p);
}
template <int M, int N, bool Local, bool Aligned> static void run(Flash_fwd_params &p, cudaStream_t s) {
    using T = Flash_fwd_kernel_traits<128, M, N, 4, false, false, cutlass::bfloat16_t>;
    auto fn = forward<M, N, Local, Aligned>;
    constexpr int bytes = T::kSmemSize;
    static thread_local int set = 0;
    int device;
    cudaGetDevice(&device);
    if (!(set & (1 << device))) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
            abort();
        set |= 1 << device;
    }
    fn<<<dim3((p.seqlen_q + M - 1) / M, 1, 16), 128, bytes, s>>>(p);
}
void flashprefill(void *q, void *k, void *v, void *o, float *lse, int nq, int nk, bool local, cudaStream_t s,
                  int mode) {
    Flash_fwd_params p{};
    p.b = 1;
    p.h = p.h_h_k_ratio = 16;
    p.h_k = 1;
    p.d = p.d_rounded = 128;
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = o;
    p.softmax_lse_ptr = lse;
    p.q_row_stride = p.o_row_stride = 2048;
    p.k_row_stride = p.v_row_stride = 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.seqlen_q = nq;
    p.seqlen_k = nk;
    p.total_q = nq;
    p.seqlen_q_rounded = (nq + 127) / 128 * 128;
    p.seqlen_k_rounded = (nk + 127) / 128 * 128;
    p.is_bf16 = true;
    p.is_causal = !local;
    p.is_seqlens_k_cumulative = true;
    p.window_size_left = local ? 2047 : nk;
    p.window_size_right = 0;
    p.scale_softmax = p.scale_softmax_rp_dropout = 1.f / sqrtf(128.f);
    p.scale_softmax_log2 = p.scale_softmax * 1.4426950408889634f;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.num_splits = 1;
    if (local)
        return run<64, 64, true, false>(p, s);
    if (nq % 128 || nk % 64)
        return run<64, 64, false, false>(p, s);
    if (mode == 1)
        return run<128, 32, false, true>(p, s);
    if (mode == 2)
        return run<64, 64, false, true>(p, s);
    return run<128, 64, false, true>(p, s);
}
// DFlash-2 sees previous context and all live proposal rows, bidirectionally.
void flashdraft(void *q, void *k, void *v, void *o, float *lse, int nq, int nk, cudaStream_t s) {
    Flash_fwd_params p{};
    p.b = 1;
    p.h = 16;
    p.h_k = p.h_h_k_ratio = 4;
    p.d = p.d_rounded = 128;
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = o;
    p.softmax_lse_ptr = lse;
    p.q_row_stride = p.o_row_stride = 2048;
    p.k_row_stride = p.v_row_stride = 512;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.seqlen_q = nq;
    p.seqlen_k = nk;
    p.total_q = nq;
    p.seqlen_q_rounded = 128;
    p.seqlen_k_rounded = (nk + 127) / 128 * 128;
    p.is_bf16 = true;
    p.is_causal = false;
    p.is_seqlens_k_cumulative = true;
    p.window_size_left = 2047;
    p.window_size_right = nq;
    p.scale_softmax = p.scale_softmax_rp_dropout = 1.f / sqrtf(128.f);
    p.scale_softmax_log2 = p.scale_softmax * 1.4426950408889634f;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.num_splits = 1;
    run<64, 64, true, false>(p, s);
}
