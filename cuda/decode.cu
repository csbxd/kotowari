#define FLASHATTENTION_DISABLE_DROPOUT
#define FLASH_NAMESPACE grouped16
#include "flash.h"
#include "packed_kernel.h"
using namespace grouped16;
using Traits = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::bfloat16_t>;
// Stock Split-KV's FP32 epilogue has a fixed 128-thread store map.
// Use all 256 threads for the wider grouping to avoid aliased writes.
struct Wide : Flash_fwd_kernel_traits<128, 128, 64, 8, false, false, cutlass::bfloat16_t> {
    using StoreLayout = cute::Layout<cute::Shape<cute::_16, cute::_16>, cute::Stride<cute::_16, cute::_1>>;
    using GmemTiledCopyOaccum = decltype(cute::make_tiled_copy(
        cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, float>{}, StoreLayout{},
        cute::Layout<cute::Shape<cute::_1, cute::_4>>{}));
};
__global__ void split8(const __grid_constant__ Flash_fwd_params p) {
    compute_attn_splitkv<Wide, true, false, false, false, true, false, true, false>(p);
}
__global__ void split(const __grid_constant__ Flash_fwd_params p) {
    compute_attn_splitkv<Traits, true, false, false, false, true, false, true, false>(p);
}
__global__ void mergekv(const __grid_constant__ Flash_fwd_params p) {
    combine_attn_seqk_parallel<Traits, 4, 7, true>(p);
}
// [1,T,16,128] -> [1,T*16,1,128]. Each warp handles a complete GQA group.
// Mask accounts for 16 query rows per position. One CTA per KV split.
void flashdecode(void *q, void *k, void *v, void *o, float *tmp, int rows, int nk, cudaStream_t s) {
    Flash_fwd_params p{};
    p.b = p.h = p.h_h_k_ratio = p.h_k = 1;
    p.d = p.d_rounded = 128;
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = o;
    p.softmax_lse_ptr = tmp;
    p.softmax_lseaccum_ptr = tmp + 128;
    p.oaccum_ptr = tmp + 128 + 128 * 128;
    p.q_row_stride = p.o_row_stride = p.k_row_stride = p.v_row_stride = 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.seqlen_q = p.total_q = rows * 16;
    p.seqlen_k = nk;
    p.seqlen_q_rounded = 128;
    p.seqlen_k_rounded = (nk + 127) / 128 * 128;
    p.is_bf16 = p.is_causal = p.is_seqlens_k_cumulative = true;
    p.window_size_left = nk;
    p.window_size_right = 0;
    p.scale_softmax = p.scale_softmax_rp_dropout = 1.f / sqrtf(128.f);
    p.scale_softmax_log2 = p.scale_softmax * 1.4426950408889634f;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.num_splits = std::min(128, (nk + 63) / 64);
    constexpr int bytes = Traits::kSmemSize;
    static thread_local int flags = 0;
    int device;
    cudaGetDevice(&device);
    if (!(flags & (1 << device))) {
        if (cudaFuncSetAttribute(split, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
            abort();
        if (cudaFuncSetAttribute(split8, cudaFuncAttributeMaxDynamicSharedMemorySize, Wide::kSmemSize) !=
            cudaSuccess)
            abort();
        flags |= 1 << device;
    }
    if (rows > 4)
        split8<<<dim3(1, p.num_splits, 1), 256, Wide::kSmemSize, s>>>(p);
    else
        split<<<dim3(1, p.num_splits, 1), 128, bytes, s>>>(p);
    mergekv<<<rows * 4, 128, 0, s>>>(p);
}
