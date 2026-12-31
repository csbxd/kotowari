#include <initializer_list>
#include <cuda_runtime.h>
#include <stdio.h>
void flashprefill(void *, void *, void *, void *, float *, int, int, bool, cudaStream_t, int);
int main() {
    int m = 8192, n = 131072;
    float *a, *b, *c, *d, *e;
    cudaMalloc(&a, m * 4096);
    cudaMalloc(&b, n * 256);
    cudaMalloc(&c, n * 256);
    cudaMalloc(&d, m * 4096);
    cudaMalloc(&e, m * 16 * 4);
    cudaMemset(a, 0, m * 4096);
    cudaMemset(b, 0, n * 256);
    cudaMemset(c, 0, n * 256);
    cudaEvent_t s, t;
    cudaEventCreate(&s);
    cudaEventCreate(&t);
    for (int i : {0, 1, 2, 0, 1, 2}) {
        flashprefill(a, b, c, d, e, m, n, false, 0, i);
        cudaEventRecord(s);
        for (int j = 0; j < 4; j++)
            flashprefill(a, b, c, d, e, m, n, false, 0, i);
        cudaEventRecord(t);
        printf("mode %d %s ", i, cudaGetErrorString(cudaDeviceSynchronize()));
        float ms;
        cudaEventElapsedTime(&ms, s, t);
        printf("%f ms %f TF\n", ms / 4, 4.0 * 2048 * m * (n - m / 2) * 4 / ms / 1e9);
    }
}
