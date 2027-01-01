// Independent replay. No engine kernels, packed weights or recorded outputs.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

using BF = __nv_bfloat16;
namespace wm = nvcuda::wmma;

extern "C" int check_open(cublasHandle_t *handle, cudaStream_t stream, int *version) {
    auto status = cublasCreate(handle);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasSetStream(*handle, stream);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasSetMathMode(*handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasGetVersion(*handle, version);
    return status;
}

extern "C" int check_close(cublasHandle_t handle) {
    return cublasDestroy(handle);
}

extern "C" int check_workspace(cublasHandle_t handle, void *storage, size_t bytes) {
    return cublasSetWorkspace(handle, storage, bytes);
}

// One warp owns a 16x16 output tile. Keep one FP32 fragment across all K
// slices, with no split-K sum and no intermediate conversion to BF16.
__global__ void ordered_wmma(const BF *x, const BF *w, float *out, int n, int k) {
    const int row = blockIdx.y * 16, col = blockIdx.x * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    for (int j = 0; j < k; j += 16) {
        wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major> a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> b;
        wm::load_matrix_sync(a, x + row * k + j, k);
        wm::load_matrix_sync(b, w + col * k + j, k);
        wm::mma_sync(acc, a, b, acc);
    }
    wm::store_matrix_sync(out + row * n + col, acc, n, wm::mem_row_major);
}

extern "C" int check_wmma_fp32(cublasHandle_t handle, const BF *x, const BF *w, float *out,
                               int t, int n, int k) {
    if (t <= 0 || n <= 0 || k <= 0 || t % 16 || n % 16 || k % 16)
        return CUBLAS_STATUS_INVALID_VALUE;
    cudaStream_t stream;
    auto status = cublasGetStream(handle, &stream);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    ordered_wmma<<<dim3(n / 16, t / 16), 32, 0, stream>>>(x, w, out, n, k);
    return cudaGetLastError();
}

// One block per dot product. For lane L, the K coordinates are 256z+8L+j.
// Accumulate even/odd subsequences separately, then reduce the active prefix
// by halves. Only lane 0 is needed, so a downward tree suffices.
__global__ void narrow(const BF *x, const BF *w, float *out, int k, int ld) {
    const int lane = threadIdx.x;
    x += blockIdx.y * k;
    w += blockIdx.x * k;
    float even = 0, odd = 0;
    for (int start = lane * 8; start < k; start += 256) {
#pragma unroll
        for (int i = start; i < start + 8; i += 2) {
            even = __fmaf_rn(float(x[i]), float(w[i]), even);
            odd = __fmaf_rn(float(x[i + 1]), float(w[i + 1]), odd);
        }
    }
    float sum = __fadd_rn(even, odd);
    for (int d = 16; d; d /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, d));
    if (lane == 0)
        out[blockIdx.y * ld + blockIdx.x] = sum;
}

// Use a distinct entry point so an older, FP32-only helper can never write
// into a BF16 destination. Both output types use the same FP32 compute mode.
extern "C" int check_linear_v2(cublasHandle_t handle, const BF *x, const BF *w, void *out, int t, int n,
                               int k, int ld, int use_tree, int bf16_out) {
    if (use_tree) {
        if (bf16_out)
            return CUBLAS_STATUS_INVALID_VALUE;
        cudaStream_t stream;
        auto status = cublasGetStream(handle, &stream);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
        narrow<<<dim3(n, t), 32, 0, stream>>>(x, w, static_cast<float *>(out), k, ld);
        return cudaGetLastError();
    }
    // Interpret each row-major matrix as the transpose in column-major order.
    const float alpha = 1, beta = 0;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &alpha, w, CUDA_R_16BF, k, x, CUDA_R_16BF,
                        k, &beta, out, bf16_out ? CUDA_R_16BF : CUDA_R_32F, ld, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT);
}
