// Build with the same SM89 flags and cuBLAS as the engine.
// Run with --bench for timings after the exact comparisons.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using B = __nv_bfloat16;
constexpr int A = 2048, V = 101024, H = 6656;
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        auto rc = (x);                                                                                       \
        if (rc != cudaSuccess) {                                                                             \
            fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(rc));                              \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
#define BL(x)                                                                                                \
    do {                                                                                                     \
        auto rc = (x);                                                                                       \
        if (rc != CUBLAS_STATUS_SUCCESS) {                                                                   \
            fprintf(stderr, "line %d: cuBLAS %d\n", __LINE__, int(rc));                                      \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
#include "../cuda/native_attention.cuh"

constexpr int cap = 1 << 20, rows = 4096;
B *q, *k, *v, *out, *ref, *scratch;
cublasHandle_t handle;
cudaStream_t stream;

// Only two keys have nonzero probabilities. The adjacent stale/future
// keys would dominate the softmax if either mask edge were off by one.
// Every dot and every PV sum uses exactly representable FP32 reductions.
__global__ void make_probe(B *q, B *k, B *v, int n, int t, int left, int right) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i / 128, d = i % 128;
    if (i < t * A)
        q[i] = B(d < 2 ? 1.f : 0.f);
    if (r >= n)
        return;
    float x = r == left - 1 || r == right + 1 ? 2048.f : -2048.f;
    float y = 0.f;
    if (r == left) {
        x = 2.09375f;
        y = -0.0078125f;
    } else if (r == right)
        x = 4.f;
    k[i] = B(d == 0 ? x : d == 1 ? y : 0.f);
    constexpr float first[] = {1.f, 0.f, 12.f}, last[] = {0.f, 1.f, -11.f};
    v[i] = B(r == left ? first[d % 3] : r == right ? last[d % 3] : 64.f);
}

void probe(int past, int t, bool local, int j) {
    int right = past + j, left = local ? std::max(0, right - 2047) : 0;
    int n = past + t, count = std::max(t * A, n * 128);
    make_probe<<<(count + 255) / 256, 256, 0, stream>>>(q, k, v, n, t, left, right);
    native_attention(handle, q, k, v, out, scratch, t, past, local, stream);
    CHECK(cudaGetLastError());
    unsigned short actual[A];
    CHECK(cudaMemcpyAsync(actual, out + j * A, sizeof(actual), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    // 2.0859375 rounds to 2.09375. After scaling, BF16 logits are
    // (0.185546875, 0.353515625). Normalized BF16 weights are
    // (0.458984375, 0.54296875). Their 12*p0-11*p1 equals -0.46484375.
    // Omitting either score rounding or rounding the probabilities
    // before normalization changes this vector. Unrounded PV gives 0xbeed.
    constexpr unsigned short expect[] = {0x3eeb, 0x3f0b, 0xbeee};
    for (int i = 0; i < A; i++)
        if (actual[i] != expect[(i % 128) % 3]) {
            fprintf(stderr, "probe local=%d past=%d t=%d j=%d i=%d expected=%04x got=%04x\n", local, past, t,
                    j, i, expect[(i % 128) % 3], actual[i]);
            exit(1);
        }
}

// A different dot-product dimension and key for every query head. The
// chosen logit exceeds all others by more than 180, so FP32 expf maps
// each nonchosen key to exactly zero. Every output column is a small
// integer selected directly from V, independent of reduction order.
__global__ void select_head(B *q, B *k, B *v, int n, int t, int left, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i / 128, d = i % 128;
    if (i < t * A)
        q[i] = B(d == (r * 37 + 13) % 128 ? 1.f : 0.f);
    if (r < n) {
        int target = left + (d * 43 % 128) * stride + d * 3 % stride;
        k[i] = B(r == target ? 2048.f : 0.f);
        v[i] = B(float((r * 41 + d * 17) % 251 - 125));
    }
}

void head_probe(int past, int t, bool local) {
    int n = past + t, count = std::max(t * A, n * 128);
    int left = local ? std::max(0, n - 2048) : 0, stride = (past - left + 1) / 128;
    select_head<<<(count + 255) / 256, 256, 0, stream>>>(q, k, v, n, t, left, stride);
    native_attention(handle, q, k, v, out, scratch, t, past, local, stream);
    CHECK(cudaGetLastError());
    std::vector<B> actual(t * A);
    CHECK(cudaMemcpyAsync(actual.data(), out, t * A * sizeof(B), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < t * A; i++) {
        int d = ((i / 128) * 37 + 13) % 128;
        int key = left + (d * 43 % 128) * stride + d * 3 % stride;
        int expected = (key * 41 + (i % 128) * 17) % 251 - 125;
        if (float(actual[i]) != expected) {
            fprintf(stderr, "head probe local=%d past=%d t=%d i=%d expected=%d got=%f\n", local, past, t, i,
                    expected, float(actual[i]));
            exit(1);
        }
    }
}

__global__ void fill(B *data, int n, int seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    unsigned u = i + seed;
    u = (u ^ (u >> 16)) * 0x7feb352d;
    u = (u ^ (u >> 15)) * 0x846ca68b;
    u ^= u >> 16;
    data[i] = B(float(int(u)) / 2147483648.f);
}

void compare(int past, int t, bool local) {
    native_attention(handle, q, k, v, out, scratch, t, past, local, stream);
    for (int j = 0; j < t; j++) {
        int start = local ? std::max(0, past + j - 2047) : 0;
        native_attention(handle, q + j * A, k + start * 128, v + start * 128, ref + j * A, scratch, 1,
                         past + j - start, local, stream);
    }
    CHECK(cudaGetLastError());
    std::vector<unsigned short> a(t * A), b(t * A);
    CHECK(cudaMemcpyAsync(a.data(), out, t * A * 2, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaMemcpyAsync(b.data(), ref, t * A * 2, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < t * A; i++)
        if (a[i] != b[i] || (a[i] & 0x7f80) == 0x7f80) {
            fprintf(stderr, "block local=%d past=%d t=%d i=%d single=%04x block=%04x\n", local, past, t, i,
                    b[i], a[i]);
            exit(1);
        }
}

// Use the original 2303-key probabilities and replay PV in ascending
// 16-key WMMA steps, accumulating in FP32 through the final BF16 cast.
__global__ void replay_swa(const B *prob, const B *value, const B *actual, unsigned *bad) {
    using namespace nvcuda::wmma;
    __shared__ __align__(32) float tile[16 * 16];
    int row = blockIdx.x * 16, col = blockIdx.y * 16;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.f);
    for (int i = 0; i < 2304; i += 16) {
        fragment<matrix_a, 16, 16, 16, B, row_major> a;
        fragment<matrix_b, 16, 16, 16, B, row_major> b;
        load_matrix_sync(a, prob + row * 2304 + i, 2304);
        load_matrix_sync(b, value + i * 128 + col, 128);
        mma_sync(acc, a, b, acc);
    }
    store_matrix_sync(tile, acc, 16, mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) {
        int r = row + i / 16, dst = r * 128 + col + i % 16;
        auto bits = __bfloat16_as_ushort(actual[dst]);
        if (__bfloat16_as_ushort(prob[r * 2304 + 2303]) || (bits & 0x7f80) == 0x7f80 ||
            bits != __bfloat16_as_ushort(B(tile[i])))
            atomicMin(bad, unsigned(dst));
    }
}

void check_swa(int past, int t) {
    native_attention(handle, q, k, v, out, scratch, t, past, true, stream);
    unsigned *bad;
    CHECK(cudaMalloc(&bad, sizeof(unsigned)));
    for (int u = 0; u + 256 < t; u += 256) {
        int skip = past + u - 2047;
        if (skip < 0)
            continue;
        // The one-stripe path leaves the normalized BF16 probabilities in scratch.
        native_attn::run(handle, q + u * A, k + skip * 128, v + skip * 128, ref, scratch,
                         {2047, 256, 2304, true, false}, 2303, stream);
        CHECK(cudaMemsetAsync(bad, 0xff, sizeof(unsigned), stream));
        replay_swa<<<dim3(256, 8), 32, 0, stream>>>(scratch, v + skip * 128, out + u * A, bad);
        unsigned index;
        CHECK(cudaMemcpyAsync(&index, bad, sizeof(index), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (index != ~0u) {
            fprintf(stderr, "SWA padding or PV mismatch past=%d t=%d tile=%d index=%u\n", past, t, u, index);
            exit(1);
        }
    }
    CHECK(cudaFree(bad));
}

void bench(int n, int t, bool local) {
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    auto run = [&] { native_attention(handle, q, k, v, out, scratch, t, n - t, local, stream); };
    run();
    int loops = n > 100000 && t > 16 ? 3 : n > 100000 || t > 16 ? 8 : 100;
    CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < loops; i++)
        run();
    CHECK(cudaEventRecord(end, stream));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    printf("local=%d nk=%d t=%d us=%.1f\n", local, n, t, ms * 1000 / loops);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

namespace dense_prefill {
using namespace native_attn;
// Dense score storage, grouping FP32 adds to match the independent
// row-major groups of four lanes in the register implementation. A
// direct per-row, strided loop has no knowledge of the MMA lane layout.
__global__ void oracle_sum(const B *logit, const float2 *stats, float *part, int m, int ld) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    int lane = threadIdx.x % 4, first = blockIdx.y * stripe;
    if (row >= m)
        return;
    float r = 0, peak = stats[row].x;
    for (int key = first + 2 * lane; key < min(ld, first + stripe); key += 8) {
        auto *a = logit + row * ld + key;
        float x = expf(float(a[0]) - peak), y = expf(float(a[1]) - peak);
        r += x + y;
    }
    r += __shfl_xor_sync(0xffffffff, r, 2);
    r += __shfl_xor_sync(0xffffffff, r, 1);
    if (!lane)
        part[row * gridDim.y + blockIdx.y] = r;
}
void oracle(const B *query, B *dest, int past, int t) {
    int tile = std::min(256, score_capacity / (heads * ceildiv(past + t, 16) * 16));
    for (int u = 0; u < t; u += tile) {
        int nr = std::min(t - u, tile), n = past + u + nr, m = nr * heads;
        Batch b{past + u, nr, ceildiv(n, 16) * 16, false, false};
        float *part = reinterpret_cast<float *>(scratch + score_capacity);
        float2 *stats = reinterpret_cast<float2 *>(part + m * b.stripes() * dim);
        int nt = ceildiv(n, 128);
        score_tile<128>
            <<<dim3(ceildiv(m, 128), nt), threads, 0, stream>>>(query + u * A, k, scratch, part, b, n);
        merge_dot_peaks<<<m, threads, 0, stream>>>(stats, part, nt);
        oracle_sum<<<dim3(ceildiv(m, 64), b.stripes()), threads, 0, stream>>>(scratch, stats, part, m,
                                                                              b.stride);
        merge_stats<false><<<m, threads, 0, stream>>>(stats, part, b.stripes());
        value_tile<128>
            <<<dim3(ceildiv(m, 64), b.stripes()), threads, 0, stream>>>(scratch, v, stats, part, b, n);
        merge_values<<<m * dim / threads, threads, 0, stream>>>(dest + u * A, part, b, b.stripes());
    }
}

void check(int n, int t) {
    oracle(q, ref, n - t, t);
    native_attention(handle, q, k, v, out, scratch, t, n - t, false, stream);
    CHECK(cudaGetLastError());
    std::vector<unsigned short> a(t * A), b(t * A);
    CHECK(cudaMemcpyAsync(b.data(), ref, t * A * 2, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaMemcpyAsync(a.data(), out, t * A * 2, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < t * A; i++) {
        if (a[i] != b[i] || (a[i] & 0x7f80) == 0x7f80) {
            fprintf(stderr, "prefill n=%d t=%d i=%d dense=%04x replay=%04x\n", n, t, i, b[i], a[i]);
            exit(1);
        }
    }
}
} // namespace dense_prefill

int main(int argc, char **argv) {
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BL(cublasCreate(&handle));
    BL(cublasSetStream(handle, stream));
    BL(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    CHECK(cudaMalloc(&k, cap * 128 * 2));
    CHECK(cudaMalloc(&v, cap * 128 * 2));
    CHECK(cudaMalloc(&q, rows * A * 2));
    CHECK(cudaMalloc(&out, rows * A * 2));
    CHECK(cudaMalloc(&ref, rows * A * 2));
    CHECK(cudaMalloc(&scratch, native_attn::workspace_bytes));
    for (int t : {1, 8, 16, 17, 255, 259}) {
        probe(13, t, false, t / 2);
        probe(2047, t, true, t / 2);
        probe(2047, t, true, t - 1);
        probe(4094, t, false, t / 2);
        probe(8191, t, false, t - 1);
    }
    for (int t : {1, 8, 16, 17, 64, 128, 131}) {
        probe(cap - t, t, false, t - 1);
        probe(cap - t, t, false, t / 2);
    }
    for (int t : {1, 2, 3, 4, 8, 15, 16, 17, 131}) {
        head_probe(2047, t, true);
        head_probe(8191, t, false);
        head_probe(cap - t, t, false);
    }
    // The first aligned tile ends immediately before a large future distractor.
    probe(2047, 257, true, 255);
    probe(0, 2305, true, 2303);
    probe(8192, 513, false, 512);
    head_probe(8192, 513, false);
    printf("BF16 rounding, normalization, masking and PV probes passed\n");
    fill<<<rows * A / 256, 256, 0, stream>>>(q, rows * A, 123);
    fill<<<cap / 2, 256, 0, stream>>>(k, cap * 128, 456);
    fill<<<cap / 2, 256, 0, stream>>>(v, cap * 128, 789);
    check_swa(0, 2305);
    for (int past : {0, 61, 1792, 2033, 2040, 2047})
        check_swa(past, 4096);
    printf("aligned SWA matches original probabilities and ascending FP32 WMMA PV\n");
    for (int t = 1; t <= 16; t++) {
        for (int past : {0, 61, 2040, 2047})
            compare(past, t, true);
        for (int past : {0, 61, 2040, 4089, 8187, 65530, 131064})
            compare(past, t, false);
    }
    // Cover every 16-key tail when the short path in a verification
    // block and the long path in an individual call meet at 65536.
    for (int past = 65521; past <= 65537; past++)
        compare(past, 16, false);
    compare(cap - 16, 16, false);
    for (int t = 1; t <= 16; t++) {
        compare(65536, t, false);
        compare(774139, t, false);
        compare(cap - 19, t, false);
    }
    printf("full and sliding block rows exactly match individual decode, including 1M\n");
    for (int t : {64, 65, 127, 128, 129, 259})
        dense_prefill::check(65536 + t, t);
    for (int t : {256, 257, 511, 512, 513, 4096})
        dense_prefill::check(8192 + t, t);
    dense_prefill::check(100000, 1696);
    dense_prefill::check(262144, 1024);
    dense_prefill::check(262145, 1024);
    dense_prefill::check(774139, 131);
    dense_prefill::check(cap, 128);
    printf("wide prefill matches dense grouped reductions through 1M\n");
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        for (int t : {1, 8, 16, 4096})
            bench(2047 + t, t, true);
        for (int t : {1, 8, 16, 128, 4096})
            bench(8192, t, false);
        for (int t : {1, 2, 3, 4, 8, 16, 128})
            bench(cap, t, false);
        for (int n : {65556, 131077, 262144, 524288, 786432})
            for (int t : {4, 8, 128})
                bench(n, t, false);
    }
    for (B *p : {k, v, q, out, ref, scratch})
        CHECK(cudaFree(p));
    BL(cublasDestroy(handle));
    CHECK(cudaStreamDestroy(stream));
}
