#include <cublasLt.h>

// One image at a time. No cudaMalloc here. GPU 1 borrows the text scratch
// buffers only between synchronized text steps. KV, taps and host scores stay live.
namespace vision {
constexpr int D = 1536, M = 8960, HD = 96, MAXN = 16384, BANK = 42 * 1024 * 1024;
constexpr size_t LT_BYTES = 1 << 20;
constexpr int MLP_TILE = 2048;
// Only FP32 workspace split-K is allowed. Above this many rows, even a
// single partial of the smallest biased projection cannot fit. Round up
// to a whole group of four patches. The exact short-batch shape matters
// because the pinned Lt split-K epilogue can round *before* adding bias.
constexpr int FULL_ROWS = 4 * (LT_BYTES / (4 * D * sizeof(float)) + 1);
static_assert(FULL_ROWS * D * sizeof(float) > LT_BYTES && FULL_ROWS <= MLP_TILE / 2);
int linear_rows(int n, int packed) {
    return max(n, min(packed, FULL_ROWS));
}
// Reserve half a tile when a full tile would leave a tiny final GEMM.
int mlp_rows(int remaining) {
    return remaining <= MLP_TILE ? remaining : min(MLP_TILE, remaining - MLP_TILE / 2);
}
struct Group {
    bool full = false;
    B *host;
    size_t size = 0;
    vector<size_t> offset;
    void read(ifstream &in, int count) {
        vector<Source> tensors(count);
        for (auto &f : tensors) {
            REQ(in >> f.path >> f.offset >> f.n >> f.k);
            offset.push_back(size);
            size += size_t(f.n) * f.k;
        }
        REQ(size <= BANK);
        CHECK(cudaHostAlloc(&host, size * 2, cudaHostAllocPortable));
        for (int i = 0; i < count; i++)
            tensors[i].read(host + offset[i]);
    }
} groups[53];
cublasLtHandle_t lt;
void load() {
    g[1].use();
    BL(cublasLtCreate(&lt));
    ifstream in("vision.idx");
    size_t bytes = 0;
    for (int i = 0; i < 53; i++) {
        auto &b = groups[i];
        if (i > 0 && i < 51)
            REQ(in >> b.full);
        // Post-norm and both adapter matrices share the penultimate group.
        b.read(in, i == 0 ? 4 : i == 51 ? 4 : i == 52 ? 1 : 16);
        bytes += b.size * 2;
    }
    fprintf(stderr, "vision pinned bytes=%zu\n", bytes);
}
// Each thread observes three groups of four values. The four warps and all
// partials within a warp have equal counts, so Welford's merge ratio is 1/2.
// Match the vectorized ATen CUDA LayerNorm tree and the affine FP32 epilogue.
__device__ float2 merge_stats(float2 a, float2 b, int count) {
    float delta = a.x - b.x;
    return make_float2(b.x + delta * .5f, (a.y + b.y) + delta * delta * count * .5f);
}
__global__ void layernorm(const B *x, B *z, const B *w, const B *b) {
    int at = blockIdx.x * D, tid = threadIdx.x;
    float2 stat = make_float2(0.f, 0.f);
#pragma unroll
    for (int group = 0; group < 3; group++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = float(x[at + (tid + group * 128) * 4 + i]);
            float delta = v - stat.x;
            stat.x += delta * (1.f / (group * 4 + i + 1));
            stat.y += delta * (v - stat.x);
        }
    }
#pragma unroll
    for (int step = 16; step; step /= 2) {
        float2 other = make_float2(__shfl_down_sync(0xffffffff, stat.x, step),
                                   __shfl_down_sync(0xffffffff, stat.y, step));
        stat = merge_stats(stat, other, 12 * (16 / step));
    }
    __shared__ float2 warp[4];
    if (tid % 32 == 0)
        warp[tid / 32] = stat;
    __syncthreads();
    if (!tid) {
        float2 a = merge_stats(warp[0], warp[2], D / 4), c = merge_stats(warp[1], warp[3], D / 4);
        stat = merge_stats(a, c, D / 2);
        warp[0] = make_float2(stat.x, rsqrtf(stat.y / D + 1.e-5f));
    }
    __syncthreads();
    float mean = warp[0].x, inv = warp[0].y;
#pragma unroll
    for (int j = tid; j < D; j += 128)
        z[at + j] = B(float(w[j]) * (inv * (float(x[at + j]) - mean)) + float(b[j]));
}
// Half-pixel centres, zero padding, FP32 tap products and sum. The patch
// linear, position embedding and their sum are three separate BF16 tensors.
__global__ void position(B *x, const B *patch, const B *table, const int *order, int h, int w) {
    int row = order[blockIdx.x];
    float y = (row / w + .5f) * 32.f / h - .5f, u = (row % w + .5f) * 32.f / w - .5f;
    int r = floorf(y), c = floorf(u);
    for (int j = threadIdx.x; j < D; j += 256) {
        float pos = 0.f;
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 2; b++)
                if (r + a >= 0 && r + a < 32 && c + b >= 0 && c + b < 32) {
                    float weight = (1.f - fabsf(y - r - a)) * (1.f - fabsf(u - c - b));
                    pos += __fmul_rn(weight, float(table[((r + a) * 32 + c + b) * D + j]));
                }
        x[blockIdx.x * D + j] = B(float(patch[row * D + j]) + bf(pos));
    }
}
// MuseGlimmerVisionRotaryEmbedding.inv_freq on CPU (Transformers 5.19.0,
// PyTorch 2.16.0). Preserve separate FP32 rounding of pow and reciprocal.
__constant__ uint32_t axial_bits[24] = {
    0x3f800000, 0x3f2e6928, 0x3eeda63c, 0x3ea1e89b, 0x3e5c9d35, 0x3e164d7a, 0x3dcccccd, 0x3d8b8754,
    0x3d3e1e95, 0x3d0186e3, 0x3cb07dc7, 0x3c707bf6, 0x3c23d70a, 0x3bdf3ee9, 0x3b98187a, 0x3b4f3e38,
    0x3b0d3169, 0x3ac0632e, 0x3a83126f, 0x3a3298ba, 0x39f35a5c, 0x39a5cb60, 0x3961e8a7, 0x3919e8f2,
};
__global__ void angles(B *trig, const int *order, int w) {
    int j = threadIdx.x, row = order[blockIdx.x];
    // The model flips (row, col) and adds one before window permutation.
    int coord = j < 24 ? row % w : row / w;
    float theta = (coord + 1) * __uint_as_float(axial_bits[j % 24]);
    trig[blockIdx.x * HD + j] = B(cosf(theta));
    trig[blockIdx.x * HD + j + 48] = B(sinf(theta));
}
// RoPE widens the BF16 projection and BF16 cos/sin, then rounds the FP32
// rotation back to BF16. Each thread owns both halves of one pair.
__global__ void rotate(B *out, const B *trig) {
    for (int pair = threadIdx.x; pair < D / 2; pair += 256) {
        int j = pair % 48, a = blockIdx.x * D + pair / 48 * HD + j;
        float x = float(out[a]), y = float(out[a + 48]);
        float cs = float(trig[blockIdx.x * HD + j]), sn = float(trig[blockIdx.x * HD + j + 48]);
        out[a] = B(__fmul_rn(x, cs) - __fmul_rn(y, sn));
        out[a + 48] = B(__fmul_rn(y, cs) + __fmul_rn(x, sn));
    }
}
// Q @ K^T and multiplication by the Python scalar 96**-0.5 each produce
// BF16. Softmax runs in FP32 and only its normalized output is narrowed.
// One warp per short row follows ATen's persistent-softmax summation order.
template <int Threads, int Items>
__global__ __launch_bounds__(Threads == 1024 ? 1024 : 128) void softmax(B *scores, int n, int packs = 0) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / Threads, lane = threadIdx.x % Threads;
    B *p = scores + row * n;
    float v[Items], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = j / 4 < packs ? (j / 4 * Threads + lane) * 4 + j % 4 : j * Threads + lane;
        v[j] = i < n ? bf(float(p[i]) * .10206207261596575f) : -INFINITY;
        mx = fmaxf(mx, v[j]);
    }
    for (int k = 16; k; k /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    if constexpr (Threads > 32) {
        __shared__ float warp[Threads / 32];
        if (!(lane % 32))
            warp[lane / 32] = mx;
        __syncthreads();
        mx = warp[lane % (Threads / 32)];
        for (int k = Threads / 64; k; k /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        v[j] = expf(v[j] - mx);
        sum += v[j];
    }
    sum = Threads == 32 ? warpsum(sum) : bsum(sum);
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = j / 4 < packs ? (j / 4 * Threads + lane) * 4 + j % 4 : j * Threads + lane;
        if (i < n)
            p[i] = B(v[j] / sum);
    }
}
__global__ void add(B *x, const B *y) {
    int j = blockIdx.x * 256 + threadIdx.x;
    x[j] = B(float(x[j]) + float(y[j]));
}
__global__ void gelu(B *out, const B *x) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float z = float(x[j]);
    out[j] = B(.5f * z * (1.f + erff(z * .7071067811865475f)));
}
__global__ void shuffle(B *out, const B *z, const int *order, int w) {
    int r = order[blockIdx.x], y = r / w, x = r % w, cell = (y / 2) * (w / 2) + x / 2;
    for (int j = threadIdx.x; j < D; j += 256)
        out[(cell * D + j) * 4 + (y % 2) * 2 + x % 2] = z[blockIdx.x * D + j];
}
// MuseGlimmerRMSNorm without gain. Keep normalized BF16 through the
// host round trip and let text layer zero apply its own centered norm.
// ATen mean over a contiguous 6656-wide FP32 tensor uses four independent
// sums per thread and reduces lanes in descending powers of two. For this
// width the thread count per row varies only for fewer than 16 rows.
__global__ void rms(B *x, const B *projection, int *bad) {
    int at = blockIdx.x * H, lane = threadIdx.x;
    float acc[4] = {};
    for (int j = lane * 4; j < H; j += blockDim.x * 4) {
#pragma unroll
        for (int t = 0; t < 4; t++) {
            float v = float(projection[at + j + t]);
            acc[t] += __fmul_rn(v, v);
        }
    }
    float sum = acc[0] + acc[1] + acc[2] + acc[3];
    __shared__ float partial[512];
    partial[lane] = sum;
    for (int step = blockDim.x / 2; step >= 32; step /= 2) {
        __syncthreads();
        if (lane < step)
            partial[lane] = sum += partial[lane + step];
    }
    if (lane < 32) {
        float inv = rms_inv<H>(warpsum(sum), 1.e-5f);
        if (!lane && !(inv > 0))
            atomicAdd(bad, 1);
        if (!lane)
            partial[0] = inv;
    }
    __syncthreads();
    for (int j = lane; j < H; j += blockDim.x)
        x[at + j] = __float2bfloat16_rn(float(projection[at + j]) * partial[0]);
}
// The launch width follows the number of cells in the original HF pack.
// Only real rows are normalized and returned to the text model.
void normalize(Rank &r, const B *projection, int count, int cells) {
    int threads = 512;
    for (int rows = 2; rows <= min(cells, 16); rows *= 2)
        threads /= 2;
    rms<<<count, threads, 0, r.s>>>(r.x, projection, r.bad);
}
// ATen dispatches bias-free projections to mm and biased projections to
// addmm. Preserve the library's native bias epilogue in both K schedules.
// Use the same 1 MiB Lt workspace limit and keep split-K partials in FP32.
void dense(Rank &r, const B *x, const B *w, B *out, int rows, int n, int k, const B *bias = nullptr) {
    float one = 1, zero = 0;
    if (!bias) {
        BL(cublasGemmEx(r.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w, CUDA_R_16BF, k, x,
                        CUDA_R_16BF, k, &zero, out, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return;
    }
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulPreference_t pref;
    BL(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    BL(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
    BL(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, rows, k));
    BL(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, rows, n));
    BL(cublasLtMatmulPreferenceCreate(&pref));
    constexpr size_t bytes = LT_BYTES;
    static_assert(2 * BANK * sizeof(B) + bytes <= size_t(V / 4) * H * sizeof(B));
    constexpr uint32_t schemes = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    BL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
                                            sizeof(bytes)));
    BL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &schemes,
                                            sizeof(schemes)));
    cublasLtMatmulHeuristicResult_t result;
    int count;
    BL(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 1, &result, &count));
    REQ(count == 1);
    BL(cublasLtMatmul(lt, op, &one, w, a, x, b, &zero, out, c, out, c, &result.algo, r.wbuf + 2 * BANK, bytes,
                      r.s));
    BL(cublasLtMatmulPreferenceDestroy(pref));
    BL(cublasLtMatrixLayoutDestroy(c));
    BL(cublasLtMatrixLayoutDestroy(b));
    BL(cublasLtMatrixLayoutDestroy(a));
    BL(cublasLtMatmulDescDestroy(op));
}
constexpr int QUERY_TILE = 256;

// Ask Lt for the complete eager PV shape, then check that exact algorithm
// on the query tile. The two full layouts describe shapes only. Neither
// the full scores nor a second output are allocated.
struct TiledPv {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t value = nullptr, prob = nullptr, output = nullptr;
    cublasLtMatmulAlgo_t algo{};
    TiledPv() = default;
    TiledPv(const TiledPv &) = delete;
    TiledPv &operator=(const TiledPv &) = delete;

    static cublasLtMatrixLayout_t matrix(int rows, int cols, int ld, int64_t stride) {
        cublasLtMatrixLayout_t layout;
        constexpr int batch = D / HD;
        BL(cublasLtMatrixLayoutCreate(&layout, CUDA_R_16BF, rows, cols, ld));
        BL(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        BL(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                            sizeof(stride)));
        return layout;
    }

    void prepare(int n, int m) {
        BL(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        value = matrix(HD, n, D, HD);
        auto full_prob = matrix(n, n, n, n * n);
        auto full_output = matrix(HD, n, HD, n * HD);
        cublasLtMatmulPreference_t pref;
        BL(cublasLtMatmulPreferenceCreate(&pref));
        constexpr uint32_t schemes = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        BL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &LT_BYTES,
                                                sizeof(LT_BYTES)));
        BL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &schemes,
                                                sizeof(schemes)));
        cublasLtMatmulHeuristicResult_t result{};
        int count;
        BL(cublasLtMatmulAlgoGetHeuristic(lt, op, value, full_prob, full_output, full_output, pref, 1,
                                         &result, &count));
        BL(cublasLtMatmulPreferenceDestroy(pref));
        BL(cublasLtMatrixLayoutDestroy(full_output));
        BL(cublasLtMatrixLayoutDestroy(full_prob));
        REQ(count == 1 && result.state == CUBLAS_STATUS_SUCCESS);
        algo = result.algo;
        prob = matrix(n, m, n, n * m);
        output = matrix(HD, m, D, HD);
        int splits;
        size_t written;
        BL(cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splits, sizeof(splits),
                                                &written));
        REQ(written == sizeof(splits) && splits <= 1);
        BL(cublasLtMatmulAlgoCheck(lt, op, value, prob, output, output, &algo, &result));
        REQ(result.state == CUBLAS_STATUS_SUCCESS && result.workspaceSize <= LT_BYTES);
    }

    void run(Rank &r, const B *v, const B *p, B *out) const {
        float one = 1, zero = 0;
        BL(cublasLtMatmul(lt, op, &one, v, value, p, prob, &zero, out, output, out, output, &algo,
                          r.wbuf + 2 * BANK, LT_BYTES, r.s));
    }

    ~TiledPv() {
        if (!op)
            return;
        if (output)
            BL(cublasLtMatrixLayoutDestroy(output));
        if (prob)
            BL(cublasLtMatrixLayoutDestroy(prob));
        if (value)
            BL(cublasLtMatrixLayoutDestroy(value));
        BL(cublasLtMatmulDescDestroy(op));
    }
};

// Tile only the queries. Each normalization sees the entire key domain.
constexpr int DENSE_KEYS = 3072;
static_assert(QUERY_TILE * MAXN <= DENSE_KEYS * DENSE_KEYS);
static_assert(size_t(16) * DENSE_KEYS * DENSE_KEYS * sizeof(B) <= size_t(4096) * 2 * F * sizeof(float));
void attend(Rank &r, B *q, B *k, B *v, B *out, int n) {
    float one = 1, zero = 0;
    B *prob = (B *)r.p;
    // All windows and small global matrices fit in the existing projection
    // scratch. Use the native shape there, including the last partial window.
    int m = n <= DENSE_KEYS ? n : QUERY_TILE;
    TiledPv pv;
    if (n > DENSE_KEYS)
        pv.prepare(n, m);
    // ATen's register path is lane-strided. The shared path groups all
    // float4 loads, the global path only complete groups of 4096 keys.
    int packs = n <= 9 * 1024 ? 0 : (n * 4 < 48 * 1024 - 128 ? (n + 4095) / 4096 : n / 4096);
    // Anchor the final tile to the last query. Recomputed rows are
    // independent and overwritten on the same stream with a full-width GEMM.
    for (int next = 0; next < n; next += m) {
        int j = min(next, n - m);
        BL(cublasGemmStridedBatchedEx(r.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, HD, &one, k, CUDA_R_16BF, D,
                                      HD, q + j * D, CUDA_R_16BF, D, HD, &zero, prob, CUDA_R_16BF, n,
                                      n * m, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (n <= 512)
            softmax<32, 16><<<4 * m, 128, 0, r.s>>>(prob, n);
        else if (n <= 1024)
            softmax<32, 32><<<4 * m, 128, 0, r.s>>>(prob, n);
        else if (n <= 2048)
            softmax<32, 64><<<4 * m, 128, 0, r.s>>>(prob, n);
        else
            softmax<1024, MAXN / 1024><<<16 * m, 1024, 0, r.s>>>(prob, n, packs);
        if (pv.op) {
            pv.run(r, v, prob, out + j * D);
            continue;
        }
        BL(cublasGemmStridedBatchedEx(r.handle, CUBLAS_OP_N, CUBLAS_OP_N, HD, m, n, &one, v, CUDA_R_16BF, D,
                                      HD, prob, CUDA_R_16BF, n, n * m, &zero, out + j * D, CUDA_R_16BF, D, HD,
                                      16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
}
#ifdef KOTOWARI_TRACE
// Opt-in oracle capture for the first vision RPC. HF exposes pre/post layer
// norms in raster order and the 50 blocks in window order. A tiled MLP
// appends to a single file, so no full-size debug tensor is allocated.
struct VisionTrace {
    const char *dir;
    cudaStream_t stream;
    const vector<int> &order;
    string layer;
    void save(const string &name, const void *src, size_t bytes, bool append = false) {
        ofstream f(string(dir) + "/" + name, ios::binary | (append ? ios::app : ios::trunc));
        f.write((const char *)src, bytes);
        f.close();
        REQ(f.good());
    }
    void tensor(const string &name, const B *src, int count, bool raster = false, bool append = false) {
        vector<B> data(count);
        CHECK(cudaMemcpyAsync(data.data(), src, count * sizeof(B), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (raster) {
            vector<B> sorted(count);
            for (size_t i = 0; i < order.size(); i++)
                copy_n(data.data() + i * D, D, sorted.data() + order[i] * D);
            data.swap(sorted);
        }
        save(name + ".bf16", data.data(), count * sizeof(B), append);
    }
    void normalized(const vector<uint16_t> &x) {
        for (auto bits : x)
            REQ((bits & 0x7f80u) != 0x7f80u);
        save("normalized.bf16", x.data(), x.size() * sizeof(B));
    }
};
#define VTRACE(...)                                                                                          \
    do {                                                                                                     \
        if (trace.dir)                                                                                       \
            trace.__VA_ARGS__;                                                                               \
    } while (0)
#else
#define VTRACE(...) ((void)0)
#endif
// packed is the complete patch count passed to HF get_image_features,
// including images that were already covered by a text KV checkpoint.
vector<uint16_t> encode(int h, int w, int packed = 0) {
    REQ(h > 0 && w > 0 && h % 2 == 0 && w % 2 == 0 && int64_t(h) * w <= MAXN);
    auto &r = g[1];
    r.use();
    int n = h * w, cells = n / 4;
    vector<int> order, windows;
    for (int y = 0; y < h; y += 32)
        for (int x = 0; x < w; x += 32) {
            windows.push_back(order.size());
            for (int i = y; i < min(y + 32, h); i++)
                for (int j = x; j < min(x + 32, w); j++)
                    order.push_back(i * w + j);
        }
    windows.push_back(n);
    // At chunk >= 4096 each peer buffer holds two MAXN*D BF16 arrays,
    // partial holds BF16 projections. The BF16 state leaves room in x
    // for the permutation and a single sin/cos table shared by all 50 blocks.
    // After shuffle, index/trig are dead. The final BF16 RMS result may
    // overwrite the whole buffer, including those temporary views.
    REQ(chunk >= 4096);
    static_assert(sizeof(B) == sizeof(uint16_t) && sizeof(int) == 2 * sizeof(B));
    static_assert(MAXN * (D + HD + 2) <= 4096 * H && MAXN / 4 <= 4096);
    static_assert(MLP_TILE * M <= 2 * 4096 * H);
    if (!packed)
        packed = n;
    REQ(packed >= n && packed % 4 == 0 && packed <= 4 * 1048576);
    const int rows = linear_rows(n, packed), linear_cells = rows / 4;
    // Pad only independent linear rows. Attention, spatial indices, the
    // residual stream and all external tensors use the real image bounds.
    B *delta = (B *)r.partial;
    B *state = r.x;
    int *index = (int *)(state + n * D);
    B *trig = (B *)(index + n);
    r.h2d(index, order.data(), n * 4);
    B *q = (B *)r.peer[0], *k = q + rows * D, *v = (B *)r.peer[1], *z = v + rows * D;
    vector<B> patches(n * 1176);
    REQ(cin.read((char *)patches.data(), patches.size() * 2));
    r.h2d(z, patches.data(), patches.size() * 2);
    auto stream = r.s;
    // z initially stores 1176-wide patches. All subsequent real writes
    // to z stop at n*D, so its zero tail survives every transformer block.
    if (rows > n)
        CHECK(cudaMemsetAsync(z + n * 1176, 0, (rows * D - n * 1176) * sizeof(B), stream));
    angles<<<n, 48, 0, stream>>>(trig, index, w);
#ifdef KOTOWARI_TRACE
    static bool first = true;
    VisionTrace trace{first ? getenv("KOTOWARI_VISION_TRACE") : nullptr, stream, order, {}};
    first = false;
    if (trace.dir) {
        REQ(*trace.dir);
        trace.save("order.i32", order.data(), order.size() * sizeof(int));
        trace.save("windows.i32", windows.data(), windows.size() * sizeof(int));
        trace.save("patches.bf16", patches.data(), patches.size() * sizeof(B));
    }
#endif
    cudaEvent_t copied[2], finished[2];
    for (int i : {0, 1}) {
        CHECK(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
        CHECK(cudaEventCreateWithFlags(&finished[i], cudaEventDisableTiming));
    }
    auto upload = [&](int i) {
        int b = i % 2;
        if (i >= 2)
            CHECK(cudaStreamWaitEvent(r.link, finished[b], 0));
        CHECK(cudaMemcpyAsync(r.wbuf + b * BANK, groups[i].host, groups[i].size * 2, cudaMemcpyHostToDevice,
                              r.link));
        CHECK(cudaEventRecord(copied[b], r.link));
    };
    upload(0);
    for (int i = 0; i < 53; i++) {
        int b = i % 2;
        auto weight = [&](int j) { return r.wbuf + b * BANK + groups[i].offset.at(j); };
        CHECK(cudaStreamWaitEvent(stream, copied[b], 0));
        if (i < 52)
            upload(i + 1);
        if (!i) {
            dense(r, z, weight(0), q, rows, D, 1176);
            VTRACE(tensor("patch_embedding", q, n * D));
            position<<<n, 256, 0, stream>>>(state, q, weight(1), index, h, w);
            VTRACE(tensor("embeddings", state, n * D, true));
            layernorm<<<n, 128, 0, stream>>>(state, state, weight(2), weight(3));
            VTRACE(tensor("ln_pre", state, n * D, true));
        } else if (i <= 50) {
            VTRACE(layer = "layer." + to_string(i - 1) + ".");
            layernorm<<<n, 128, 0, stream>>>(state, z, weight(0), weight(1));
            VTRACE(tensor(trace.layer + "norm1", z, n * D));
            B *dest[] = {q, k, v};
            for (int j = 0; j < 3; j++) {
                dense(r, z, weight(2 + j * 2), dest[j], rows, D, D, weight(3 + j * 2));
                if (j != 2)
                    rotate<<<n, 256, 0, stream>>>(dest[j], trig);
                VTRACE(tensor(trace.layer + "qkv"[j], dest[j], n * D));
            }
            if (groups[i].full)
                attend(r, q, k, v, z, n);
            else
                for (size_t j = 1; j < windows.size(); j++) {
                    int base = windows[j - 1] * D;
                    attend(r, q + base, k + base, v + base, z + base, windows[j] - windows[j - 1]);
                }
            VTRACE(tensor(trace.layer + "attention", z, n * D));
            dense(r, z, weight(8), delta, rows, D, D, weight(9));
            add<<<n * D / 256, 256, 0, stream>>>(state, delta);
            VTRACE(tensor(trace.layer + "attn_residual", state, n * D));
            layernorm<<<n, 128, 0, stream>>>(state, z, weight(10), weight(11));
            VTRACE(tensor(trace.layer + "norm2", z, n * D));
            for (int j = 0; j < rows;) {
                int m = mlp_rows(rows - j);
                dense(r, z + j * D, weight(12), q, m, M, D, weight(13));
                gelu<<<m * M / 256, 256, 0, stream>>>(q, q);
                VTRACE(tensor(trace.layer + "gelu", q, min(m, n - j) * M, false, j != 0));
                dense(r, q, weight(14), delta + j * D, m, D, M, weight(15));
                j += m;
            }
            add<<<n * D / 256, 256, 0, stream>>>(state, delta);
            VTRACE(tensor(trace.layer + "output", state, n * D));
        } else if (i == 51) {
            layernorm<<<n, 128, 0, stream>>>(state, z, weight(0), weight(1));
            VTRACE(tensor("ln_post", z, n * D, true));
            shuffle<<<n, 256, 0, stream>>>(q, z, index, w);
            VTRACE(tensor("shuffle", q, n * D));
            if (rows > n)
                CHECK(cudaMemsetAsync(q + n * D, 0, (rows - n) * D * sizeof(B), stream));
            for (int j = 0; j < 2; j++) {
                dense(r, q, weight(j + 2), delta, linear_cells, 4096, j ? 4096 : 6144);
                gelu<<<linear_cells * 16, 256, 0, stream>>>(q, delta);
                VTRACE(tensor("adapter." + to_string(j), q, cells * 4096));
            }
        } else {
            dense(r, q, weight(0), delta, linear_cells, H, 4096);
            VTRACE(tensor("projection", delta, cells * H));
            normalize(r, delta, cells, packed / 4);
        }
        CHECK(cudaEventRecord(finished[b], stream));
    }
    vector<uint16_t> result(cells * H);
    CHECK(cudaMemcpyAsync(result.data(), r.x, result.size() * sizeof(B), cudaMemcpyDeviceToHost, stream));
    REQ(r.errors() == 0);
    VTRACE(normalized(result));
    for (int i : {0, 1}) {
        CHECK(cudaEventDestroy(copied[i]));
        CHECK(cudaEventDestroy(finished[i]));
    }
    return result;
}
#undef VTRACE
} // namespace vision
