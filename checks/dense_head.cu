// Offline, one-process adapter. Compile the actual Rank::last, including
// its two execution paths. No changes to normalization, head or softcap.
// A trace sink copies the original FP32 accumulator before softcapping.
#include <cuda_runtime.h>
#include <initializer_list>
#include <cstdlib>
#include <cstring>
#include "trace.cuh"
#undef TRACE_PREFILL

namespace dense {
struct Capture {
    int rank = -1, n = 0, seen = 0;
    float *acc = nullptr;
    template <class T>
    void write(cudaStream_t s, int id, int layer, const char *label, const T *p, int rows,
               std::initializer_list<int> dims) {
        const char *labels[] = {"final", "acc_logits", "logits"};
        if (layer != -1 || id != rank || n != rows || seen >= 3 || std::strcmp(label, labels[seen]) != 0 ||
            dims.size() != 1 || *dims.begin() != (!seen ? 6656 : 101024) || sizeof(T) != (!seen ? 2 : 4))
            std::abort();
        if (seen++ == 1 &&
            cudaMemcpyAsync(acc, p, n * 101024 * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            std::abort();
    }
    template <class... T> void qkv_accumulators(T &&...) { std::abort(); }
    template <class... T> void attention_inputs(T &&...) { std::abort(); }
    template <class... T> void long_context(T &&...) { std::abort(); }
    template <class... T> void mlp_accumulators(T &&...) { std::abort(); }
    template <class... T> void long_prompt(T &&...) { std::abort(); }
    template <class... T> void begin(T &&...) { std::abort(); }
    template <class... T> void commit(T &&...) { std::abort(); }
};
static Capture sink;
} // namespace dense
#define TRACE_PREFILL(...) dense::sink.__VA_ARGS__
// This adapter is a shared object. The engine's main is never entered.
#include "engine.cu"
#undef TRACE_PREFILL

// Force a loud failure if the harness ever reaches the draft network.
void flashdraft(void *, void *, void *, void *, float *, int, int, cudaStream_t) {
    std::abort();
}

extern "C" void dense_open() {
    static_assert(V == 101024 && H == 6656 && DW == 16 && sizeof(B) == 2);
    REQ(files.empty() && cublasLtGetVersion() == 130403 && !raw && !draft_enabled && !rpc_mode);
    int original;
    CHECK(cudaGetDevice(&original));
    ifstream idx("model.idx");
    Source f;
    while (idx >> f.path >> f.offset >> f.n >> f.k)
        files.push_back(f);
    REQ(files.size() == 627 && files.back().n == 2 * V && files.back().k == H);
    for (int rank = 0; rank < 2; rank++) {
        auto &r = g[rank];
        r.id = rank;
        r.use();
        CHECK(cudaStreamCreateWithFlags(&r.s, cudaStreamNonBlocking));
        BL(cublasCreate(&r.handle));
        BL(cublasSetStream(r.handle, r.s));
        BL(cublasSetMathMode(r.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        r.bad = r.alloc<int>(2);
        CHECK(cudaMemsetAsync(r.bad, 0, 2 * sizeof(int), r.s));
        r.wbuf = r.alloc<B>(size_t(V / 4) * H);
        CHECK(cudaHostAlloc(&r.staging, size_t(V / 4) * H * 2, cudaHostAllocPortable));
        REQ(r.cur == 1);
        r.finalw = r.gain();
        r.cur = 626;
        for (int i = 0; i < 4; i++)
            r.head[i] = r.load(1, false, i);
        CHECK(cudaFreeHost(r.staging));
        REQ(r.coded == 4 && !r.fallback && r.verified == size_t(V) * H * 2 && !r.errors());
        constexpr int head_scratch = DW * (V / 4);
        r.p = r.alloc<float>(head_scratch + size_t(128) * V);
        r.scores = r.p + head_scratch;
        CHECK(cudaHostAlloc(&r.cpu, size_t(128) * V * 4, cudaHostAllocPortable));
        r.sync();
    }
    CHECK(cudaSetDevice(original));
}

// All pointers are device pointers. The caller owns their lifetimes and
// fences the producer stream first. Preserve original CUDA device selection.
extern "C" void dense_last(int rank, int end, int n, B *x, B *final, float *acc, float *out) {
    REQ((rank == 0 || rank == 1) && n >= 1 && n <= 128 && n <= end && end <= 4096);
    int original;
    CHECK(cudaGetDevice(&original));
    auto &r = g[rank];
    r.use();
    r.x = x;
    r.hidden = final;
    dense::sink = {rank, n, 0, acc};
    r.last(end, n);
    REQ(dense::sink.seen == 3);
    r.d2d(out, r.scores, size_t(n) * V * 4);
    REQ(r.errors() == 0);
    r.x = nullptr;
    r.hidden = nullptr;
    dense::sink = {};
    CHECK(cudaSetDevice(original));
}
