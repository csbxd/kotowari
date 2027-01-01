// Offline adapter. The engine's main is never entered. Build the same
// global attention entry point, including its real Rank and Lt plan.
#include "engine.cu"

void flashdraft(void *, void *, void *, void *, float *, int, int, cudaStream_t) {
    std::abort();
}

extern "C" int vision_open(cudaStream_t stream, float *scores, B *weights) {
    static_assert(vision::MAXN == 16384 && vision::D == 1536 && vision::HD == 96 && sizeof(B) == 2);
    static_assert(vision::DENSE_KEYS == 3072 && vision::QUERY_TILE == 256);
    static_assert(4096 * 2 * F * sizeof(float) == (312 << 20));
    static_assert(2 * vision::BANK * sizeof(B) == (168 << 20) && vision::LT_BYTES == (1 << 20));
    REQ(cublasLtGetVersion() == 130403);
    auto &r = g[0];
    r.s = stream;
    r.p = scores;
    r.wbuf = weights;
    BL(cublasCreate(&r.handle));
    BL(cublasSetStream(r.handle, stream));
    BL(cublasSetMathMode(r.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    BL(cublasLtCreate(&vision::lt));
    int count = 0;
    for (int n = vision::DENSE_KEYS + 4; n <= vision::MAXN; n += 4) {
        vision::TiledPv plan;
        plan.prepare(n, vision::QUERY_TILE);
        ++count;
    }
    return count;
}

extern "C" void vision_attend(int n, B *q, B *k, B *v, B *out) {
    REQ(n > 0 && n % 4 == 0 && n <= vision::MAXN);
    vision::attend(g[0], q, k, v, out, n);
    CHECK(cudaGetLastError());
    g[0].sync();
}

extern "C" void vision_close() {
    BL(cublasLtDestroy(vision::lt));
    BL(cublasDestroy(g[0].handle));
}
