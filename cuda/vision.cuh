// One image at a time. No cudaMalloc here. GPU 1 borrows the text scratch
// buffers only between synchronized text steps. KV, taps and host scores stay live.
namespace vision {
constexpr int D = 1536, M = 8960, HD = 96, MAXN = 16384, BANK = 42 * 1024 * 1024;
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
void load() {
    g[1].use();
    ifstream in("vision.idx");
    size_t bytes = 0;
    for (int i = 0; i < 53; i++) {
        auto &b = groups[i];
        if (i > 0 && i < 51)
            REQ(in >> b.full);
        // Last group combines post-norm and both adapter matrices.
        b.read(in, i == 0 ? 4 : i == 51 ? 4 : i == 52 ? 1 : 16);
        bytes += b.size * 2;
    }
    fprintf(stderr, "vision pinned bytes=%zu\n", bytes);
}
__global__ void layernorm(float *x, B *z, const B *w, const B *b) {
    int at = blockIdx.x * D;
    float s = 0;
    for (int j = threadIdx.x; j < D; j += 256)
        s += x[at + j];
    float mean = bsum(s) / D;
    s = 0;
    for (int j = threadIdx.x; j < D; j += 256) {
        float y = x[at + j] - mean;
        s += y * y;
    }
    float inv = rsqrtf(bsum(s) / D + 1e-5f);
    for (int j = threadIdx.x; j < D; j += 256) {
        float y = (x[at + j] - mean) * inv * float(w[j]) + float(b[j]);
        if (z)
            z[at + j] = B(y);
        else
            x[at + j] = y;
    }
}
__global__ void position(float *x, const float *patch, const B *table, const int *order, int h, int w) {
    int row = order[blockIdx.x];
    float y = (row / w + .5f) * (32.f / h) - .5f, u = (row % w + .5f) * (32.f / w) - .5f;
    int r = floorf(y), c = floorf(u);
    for (int j = threadIdx.x; j < D; j += 256) {
        float z = patch[row * D + j];
        for (int a = r; a <= r + 1; a++)
            for (int b = c; b <= c + 1; b++)
                if (a >= 0 && a < 32 && b >= 0 && b < 32)
                    z += (1 - fabsf(y - a)) * (1 - fabsf(u - b)) * float(table[(a * 32 + b) * D + j]);
        x[blockIdx.x * D + j] = z;
    }
}
__global__ void rotate(B *out, const float *p, const B *b, const int *order, int w, bool rotary) {
    int j = threadIdx.x, row = order[blockIdx.x];
    int coord = j < 24 ? row % w : row / w;
    float angle = (coord + 1) * powf(10000.f, -(j % 24) / 24.f), sn = 0, cs = 1;
    if (rotary)
        sincosf(angle, &sn, &cs);
    for (int head = 0; head < 16; head++) {
        int i = head * HD + j, a = blockIdx.x * D + i;
        float x = p[a] + float(b[i]), y = p[a + 48] + float(b[i + 48]);
        out[a] = B(x * cs - y * sn);
        out[a + 48] = B(y * cs + x * sn);
    }
}
__global__ void softmax(B *prob, const float *x, int n) {
    int at = blockIdx.x * n;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += 256)
        mx = fmaxf(mx, x[at + j]);
    __shared__ float warp[8];
    for (int k = 16; k; k /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    if (!(threadIdx.x % 32))
        warp[threadIdx.x / 32] = mx;
    __syncthreads();
    mx = warp[threadIdx.x % 8];
    for (int k = 4; k; k /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    float sum = 0;
    for (int j = threadIdx.x; j < n; j += 256)
        sum += expf((x[at + j] - mx) * rsqrtf(96.f));
    sum = bsum(sum);
    for (int j = threadIdx.x; j < n; j += 256)
        prob[at + j] = B(expf((x[at + j] - mx) * rsqrtf(96.f)) / sum);
}
__global__ void add(float *x, const float *y, const B *b) {
    int j = blockIdx.x * 256 + threadIdx.x;
    x[j] += y[j] + float(b[j % D]);
}
__global__ void gelu(B *out, const float *x, const B *b, int width) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float z = x[j] + (b ? float(b[j % width]) : 0.f);
    out[j] = B(.5f * z * (1.f + erff(z * .7071067811865475f)));
}
__global__ void shuffle(B *out, const B *z, const int *order, int w) {
    int r = order[blockIdx.x], y = r / w, x = r % w, cell = (y / 2) * (w / 2) + x / 2;
    for (int j = threadIdx.x; j < D; j += 256)
        out[(cell * D + j) * 4 + (y % 2) * 2 + x % 2] = z[blockIdx.x * D + j];
}
__global__ void rms(float *x, int *bad) {
    int at = blockIdx.x * H;
    float s = 0;
    for (int j = threadIdx.x; j < H; j += 256)
        s += x[at + j] * x[at + j];
    float inv = rsqrtf(bsum(s) / H + 1e-5f);
    if (!threadIdx.x && !(inv > 0))
        atomicAdd(bad, 1);
    for (int j = threadIdx.x; j < H; j += 256)
        x[at + j] *= inv;
}
void dense(Rank &r, const B *x, const B *w, float *out, int rows, int n, int k) {
    float one = 1, zero = 0;
    BL(cublasGemmEx(r.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w, CUDA_R_16BF, k, x, CUDA_R_16BF,
                    k, &zero, out, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// Tile only the queries. Each normalization sees the entire key domain.
void attend(Rank &r, B *q, B *k, B *v, B *out, int n) {
    float one = 1, zero = 0;
    B *prob = (B *)(r.p + 16 * 128 * MAXN);
    for (int j = 0; j < n; j += 128) {
        int m = min(n - j, 128);
        BL(cublasGemmStridedBatchedEx(r.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, HD, &one, k, CUDA_R_16BF, D,
                                      HD, q + j * D, CUDA_R_16BF, D, HD, &zero, r.p, CUDA_R_32F, n, n * m, 16,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        softmax<<<16 * m, 256, 0, r.s>>>(prob, r.p, n);
        BL(cublasGemmStridedBatchedEx(r.handle, CUBLAS_OP_N, CUBLAS_OP_N, HD, m, n, &one, v, CUDA_R_16BF, D,
                                      HD, prob, CUDA_R_16BF, n, n * m, &zero, out + j * D, CUDA_R_16BF, D, HD,
                                      16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
}
vector<float> encode(int h, int w) {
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
    // For chunk >= 4096: x and partial each hold MAXN*D floats,
    // each peer buffer holds two MAXN*D BF16 arrays. p is 312 MiB.
    int *index = (int *)r.lse;
    r.h2d(index, order.data(), n * 4);
    B *q = (B *)r.peer[0], *k = q + n * D, *v = (B *)r.peer[1], *z = v + n * D;
    vector<B> patches(n * 1176);
    REQ(cin.read((char *)patches.data(), patches.size() * 2));
    r.h2d(z, patches.data(), patches.size() * 2);
    auto stream = r.s;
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
            dense(r, z, weight(0), r.partial, n, D, 1176);
            position<<<n, 256, 0, stream>>>(r.x, r.partial, weight(1), index, h, w);
            layernorm<<<n, 256, 0, stream>>>(r.x, nullptr, weight(2), weight(3));
        } else if (i <= 50) {
            layernorm<<<n, 256, 0, stream>>>(r.x, z, weight(0), weight(1));
            B *dest[] = {q, k, v};
            for (int j = 0; j < 3; j++) {
                dense(r, z, weight(2 + j * 2), r.partial, n, D, D);
                rotate<<<n, 48, 0, stream>>>(dest[j], r.partial, weight(3 + j * 2), index, w, j != 2);
            }
            if (groups[i].full)
                attend(r, q, k, v, z, n);
            else
                for (size_t j = 1; j < windows.size(); j++) {
                    int base = windows[j - 1] * D;
                    attend(r, q + base, k + base, v + base, z + base, windows[j] - windows[j - 1]);
                }
            dense(r, z, weight(8), r.partial, n, D, D);
            add<<<n * D / 256, 256, 0, stream>>>(r.x, r.partial, weight(9));
            layernorm<<<n, 256, 0, stream>>>(r.x, z, weight(10), weight(11));
            for (int j = 0; j < n; j += 2048) {
                int m = min(2048, n - j);
                dense(r, z + j * D, weight(12), r.p, m, M, D);
                gelu<<<m * M / 256, 256, 0, stream>>>(q, r.p, weight(13), M);
                dense(r, q, weight(14), r.partial + j * D, m, D, M);
            }
            add<<<n * D / 256, 256, 0, stream>>>(r.x, r.partial, weight(15));
        } else if (i == 51) {
            layernorm<<<n, 256, 0, stream>>>(r.x, z, weight(0), weight(1));
            shuffle<<<n, 256, 0, stream>>>(q, z, index, w);
            for (int j = 0; j < 2; j++) {
                dense(r, q, weight(j + 2), r.p, cells, 4096, j ? 4096 : 6144);
                gelu<<<cells * 16, 256, 0, stream>>>(q, r.p, nullptr, 4096);
            }
        } else {
            dense(r, q, weight(0), r.x, cells, H, 4096);
            rms<<<cells, 256, 0, stream>>>(r.x, r.bad);
        }
        CHECK(cudaEventRecord(finished[b], stream));
    }
    vector<float> result(cells * H);
    CHECK(cudaMemcpyAsync(result.data(), r.x, result.size() * 4, cudaMemcpyDeviceToHost, stream));
    REQ(r.errors() == 0);
    for (int i : {0, 1}) {
        CHECK(cudaEventDestroy(copied[i]));
        CHECK(cudaEventDestroy(finished[i]));
    }
    return result;
}
} // namespace vision
