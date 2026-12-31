#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <algorithm>
using B = __nv_bfloat16;
void flashdecode(void *, void *, void *, void *, float *, int, int, cudaStream_t);
void flashprefill(void *, void *, void *, void *, float *, int, int, bool, cudaStream_t, int);
#define CK(x)                                                                                                \
    do {                                                                                                     \
        auto ec = x;                                                                                         \
        if (ec != cudaSuccess) {                                                                             \
            fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(ec));                                    \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
__global__ void fill(B *b, int n, int seed, bool ones) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned u = i + seed;
        u = (u ^ (u >> 16)) * 0x7feb352d;
        u = (u ^ (u >> 15)) * 0x846ca68b;
        u ^= u >> 16;
        b[i] = ones ? 1.f : float(int(u)) / 2147483648.f;
    }
}
int main() {
    B *q, *k, *v, *o, *ref;
    float *scratch;
    constexpr int n = 1048576 * 128;
    CK(cudaMalloc(&q, 8 * 4096));
    CK(cudaMalloc(&k, n * 2));
    CK(cudaMalloc(&v, n * 2));
    CK(cudaMalloc(&o, 8 * 4096));
    CK(cudaMalloc(&ref, 8 * 4096));
    CK(cudaMalloc(&scratch, 2200000 * 4));
    std::vector<unsigned short> a(16384), b(16384);
    for (int uniform : {0, 1}) {
        fill<<<64, 256>>>(q, 16384, 353, uniform);
        fill<<<n / 256, 256>>>(k, n, 1117, uniform);
        fill<<<n / 256, 256>>>(v, n, 1927, uniform);
        for (int end : {8, 34, 128, 2048, 8446, 65536, 1048576}) {
            // Keep each test within the same split partition as in generation.
            for (int rows = 1; rows <= 8; rows++) {
                flashdecode(q, k, v, o, scratch, rows, end, 0);
                for (int j = 0; j < rows; j++)
                    flashdecode(q + j * 2048, k, v, ref + j * 2048, scratch, 1, end - rows + j + 1, 0);
                CK(cudaMemcpy(a.data(), o, rows * 4096, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), ref, rows * 4096, cudaMemcpyDeviceToHost));
                int failures = 0;
                for (int j = 0; j < rows * 2048; j++)
                    failures += a[j] != b[j] || (a[j] & 0x7f80) == 0x7f80 || (uniform && a[j] != 0x3f80);
                if (failures) {
                    fprintf(stderr, "uniform=%d end=%d rows=%d mismatch=%d\n", uniform, end, rows, failures);
                    return 1;
                }
            }
            printf("uniform=%d end=%d 1..8 rows match individual decode, nonfinite=0\n", uniform, end);
        }
    }
}
