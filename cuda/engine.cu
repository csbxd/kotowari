#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <iostream>
#include <thread>
#include <fcntl.h>
#include <unistd.h>
#include "codec.cuh"
#include "ops.cuh"
#include "draft_ops.cuh"
using namespace std;
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        auto ec = (x);                                                                                       \
        if (ec != cudaSuccess) {                                                                             \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(ec));               \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
#define BL(x)                                                                                                \
    do {                                                                                                     \
        auto ec = (x);                                                                                       \
        if (ec != CUBLAS_STATUS_SUCCESS) {                                                                   \
            fprintf(stderr, "cuBLAS line %d status %d\n", __LINE__, int(ec));                                \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
#define REQ(x)                                                                                               \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            fprintf(stderr, "failed %s line %d\n", #x, __LINE__);                                            \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
void flashprefill(void *, void *, void *, void *, float *, int, int, bool, cudaStream_t, int);
void flashdecode(void *, void *, void *, void *, float *, int, int, cudaStream_t);
double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
struct Source {
    string path;
    long offset;
    int n, k;
    void read(void *ptr, long off = 0, long bytes = 0) const {
        int fd = open(path.c_str(), O_RDONLY);
        REQ(fd >= 0);
        if (!bytes)
            bytes = long(n) * k * 2;
        while (bytes) {
            auto m = pread(fd, ptr, min(bytes, 256L << 20), off + offset);
            REQ(m > 0);
            ptr = (char *)ptr + m;
            off += m;
            bytes -= m;
        }
        close(fd);
    }
};
vector<Source> files;
int chunk = 8192, cap = 1048576, mode = 1;
bool raw = false;
int tile = 1024;
float control = 0;
struct Media {
    int start;
    vector<float> rows;
};
vector<Media> media;
struct Layer {
    B *norm[4], *k, *v;
    Matrix qg, o, up, down;
};
B *embed, *input;
struct Rank {
    int id, cur = 1;
    size_t bytes = 0, weights = 0, kvbytes = 0, verified = 0, plain = 0;
    int coded = 0, fallback = 0;
    cudaStream_t s, link;
    cudaEvent_t done, ready;
    cublasHandle_t handle;
    float *x, *partial, *peer[2], *p, *lse, *scores, *cpu;
    B *wbuf, *a, *q, *hidden, *sk, *sv, *finalw;
    int *bad;
    float *directions;
    unsigned short *staging;
    Layer L[52];
    Matrix head[4];
    template <class T> T *alloc(size_t n) {
        T *ptr;
        CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        bytes += n * sizeof(T);
        return ptr;
    }
    void use() { CHECK(cudaSetDevice(id)); }
    void sync() { CHECK(cudaStreamSynchronize(s)); }
    void h2d(void *to, const void *from, size_t n) {
        CHECK(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, s));
    }
    void d2d(void *to, const void *from, size_t n) {
        CHECK(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, s));
    }
    int errors() {
        int e;
        CHECK(cudaMemcpyAsync(&e, bad, 4, cudaMemcpyDeviceToHost, s));
        sync();
        return e;
    }
    B *gain() {
        unsigned short buf[H];
        auto f = files.at(cur++);
        REQ(f.k == H && f.n == 1);
        f.read(buf);
        auto d = alloc<B>(H);
        h2d(d, buf, H * 2);
        sync();
        return d;
    }
    Matrix load(int parts, bool col = false, int part = -1, bool replicate = false) {
        int n = 0, k = 0;
        for (int j = 0; j < parts; j++) {
            auto f = files.at(cur + j);
            int rows = part >= 0 ? V / 4 : (col || replicate) ? f.n : f.n / 2;
            k = col ? f.k / 2 : f.k;
            REQ(k % 256 == 0 && n + rows <= V / 4);
            long offset = part >= 0 ? id * V + part * rows : (col || replicate) ? 0 : id * rows;
            size_t bufsize = size_t(rows) * f.k;
            REQ(bufsize <= size_t(5 * H) * H && size_t(n + rows) * k <= size_t(V / 4) * H);
            f.read(staging, offset * f.k * 2, bufsize * 2);
            if (col) {
                CHECK(cudaMemcpy2DAsync(wbuf + n * k, k * 2, staging + id * k, f.k * 2, k * 2, rows,
                                        cudaMemcpyHostToDevice, s));
            } else
                h2d(wbuf + n * k, staging, bufsize * 2);
            sync();
            n += rows;
        }
        if (part < 0)
            cur += parts;
        Matrix m{nullptr, n, k, !raw};
        int blocks = n * k / 256;
        if (!raw) {
            m.data = alloc<unsigned char>(m.bytes());
            encode<<<(blocks + 3) / 4, 128, 0, s>>>((unsigned short *)wbuf, m.data, blocks, bad);
            int overflow = errors();
            if (overflow) {
                CHECK(cudaFree(m.data));
                bytes -= m.bytes();
                m.packed = false;
                fallback++;
                CHECK(cudaMemsetAsync(bad, 0, 2 * sizeof(int), s));
                fprintf(stderr, "native fallback rank=%d file_index=%d groups=%d\n", id, cur, overflow);
            } else {
                unpack<true><<<(blocks + 3) / 4, 128, 0, s>>>(m.data, blocks, (uint4 *)wbuf, bad);
                REQ(errors() == 0);
                verified += size_t(n) * k * 2;
                coded++;
            }
        }
        if (!m.packed) {
            m.data = alloc<unsigned char>(m.bytes());
            d2d(m.data, wbuf, m.bytes());
            plain += m.bytes();
        }
        return m;
    }
#include "draft_rank.cuh"
    void init(int rank) {
        id = rank;
        use();
        CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CHECK(cudaStreamCreateWithFlags(&link, cudaStreamNonBlocking));
        BL(cublasCreate(&handle));
        BL(cublasSetStream(handle, s));
        BL(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        float table[64];
        for (int i = 0; i < 64; i++)
            table[i] = float(1.0 / pow(500000., i / 64.));
        CHECK(cudaMemcpyToSymbol(freq, table, sizeof(table)));
        bad = alloc<int>(2);
        CHECK(cudaMemsetAsync(bad, 0, 2 * sizeof(int), s));
        wbuf = alloc<B>(size_t(V / 4) * H);
        CHECK(cudaHostAlloc(&staging, size_t(5 * H) * H * 2, cudaHostAllocPortable));
        directions = alloc<float>(51 * H);
        vector<float> vec(51 * H);
        REQ(ifstream("direction.bin", ios::binary).read((char *)vec.data(), vec.size() * 4));
        h2d(directions, vec.data(), vec.size() * 4);
        sync();
        size_t start = bytes;
        finalw = gain();
        for (int i = 0; i < 52; i++) {
            auto &z = L[i];
            for (auto &w : z.norm)
                w = gain();
            z.qg = load(4);
            z.o = load(1, true);
            z.up = load(2);
            z.down = load(1, true);
            REQ(z.qg.n == G && z.o.k == A && z.up.n == F * 2 && z.down.k == F);
            if (i % 10 == 0)
                fprintf(stderr, "rank=%d loaded_layer=%d\n", id, i);
        }
        for (int j = 0; j < 4; j++)
            head[j] = load(1, false, j);
        REQ(cur == 626);
        weights = bytes - start;
        if (draft_enabled)
            init_draft();
        CHECK(cudaFreeHost(staging));
        for (int i = 0; i < 52; i++) {
            int n = i % 4 == 3 ? cap : RING;
            L[i].k = alloc<B>(n * 128);
            L[i].v = alloc<B>(n * 128);
            kvbytes += size_t(n) * 512;
        }
        x = alloc<float>(chunk * H);
        partial = alloc<float>(chunk * H);
        for (auto &b : peer)
            b = alloc<float>(chunk * H);
        p = alloc<float>(chunk * 2 * F);
        hidden = alloc<B>(chunk * H);
        a = alloc<B>(chunk * F);
        q = alloc<B>(chunk * A);
        lse = alloc<float>(max(2200000, chunk * 16));
        sk = alloc<B>((chunk + 2048) * 128);
        sv = alloc<B>((chunk + 2048) * 128);
        scores = alloc<float>(V * 128);
        CHECK(cudaHostAlloc(&cpu, V * 128 * 4, cudaHostAllocPortable));
        sync();
        mem("loaded");
    }
    void mem(const char *what) {
        size_t fr, total;
        CHECK(cudaMemGetInfo(&fr, &total));
        fprintf(stderr,
                "%s rank=%d weights=%zu kv=%zu work=%zu allocated=%zu free=%zu device_total=%zu coded=%d "
                "fallback=%d verified_bytes=%zu plain=%zu mismatch=0\n",
                what, id, weights, kvbytes, bytes - weights - kvbytes - draftbytes, bytes, fr, total, coded,
                fallback, verified, plain);
    }
    template <int T> void narrow(Matrix w, B *in, float *out) {
        if (w.packed)
            mv<T, true><<<(w.n + 3) / 4, 128, 0, s>>>(w, (uint4 *)in, out);
        else
            mv<T, false><<<(w.n + 3) / 4, 128, 0, s>>>(w, (uint4 *)in, out);
    }
    void mat(Matrix w, B *in, float *out, int t, int ld = 0, float *remote = nullptr) {
        if (!ld && t <= DW) {
            switch (t) {
            case 1:
                return narrow<1>(w, in, out);
            case 2:
                return narrow<2>(w, in, out);
            case 3:
                return narrow<3>(w, in, out);
            case 4:
                return narrow<4>(w, in, out);
            case 5:
                return narrow<5>(w, in, out);
            case 6:
                return narrow<6>(w, in, out);
            case 7:
                return narrow<7>(w, in, out);
            case 8:
                return narrow<8>(w, in, out);
            case 9:
                return narrow<9>(w, in, out);
            case 10:
                return narrow<10>(w, in, out);
            case 11:
                return narrow<11>(w, in, out);
            case 12:
                return narrow<12>(w, in, out);
            case 13:
                return narrow<13>(w, in, out);
            case 14:
                return narrow<14>(w, in, out);
            case 15:
                return narrow<15>(w, in, out);
            case 16:
                return narrow<16>(w, in, out);
            }
        }
        auto wt = (B *)w.data;
        if (w.packed) {
            int b = w.n * w.k / 256;
            unpack<false><<<(b + 3) / 4, 128, 0, s>>>(w.data, b, (uint4 *)wbuf, nullptr);
            wt = wbuf;
        }
        float one = 1.f, zero = 0.f;
        // Begin transferring each completed FP32 stripe while the next
        // stripe is still in cuBLAS. No peer atomics and no narrowing.
        int stride = remote ? tile : t;
        for (int base = 0; base < t; base += stride) {
            int rows = min(stride, t - base);
            BL(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, w.n, rows, w.k, &one, wt, CUDA_R_16BF, w.k,
                            in + base * w.k, CUDA_R_16BF, w.k, &zero, out + base * (ld ? ld : w.n),
                            CUDA_R_32F, ld ? ld : w.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            if (remote) {
                CHECK(cudaEventRecord(ready, s));
                CHECK(cudaStreamWaitEvent(link, ready, 0));
                CHECK(cudaMemcpyPeerAsync(remote + base * H, 1 - id, out + base * H, id, rows * H * 4, link));
            }
        }
    }
    void start(int t) {
        h2d(hidden, input, t * H * 2);
        norm<true><<<t, 512, 0, s>>>(x, hidden, hidden, L[0].norm[0], bad);
    }
    void ring(B *cache, B *tmp, int pos, int t, bool store) {
        int count = store ? min(RING, t) : min(2047, pos);
        int offset = store ? pos + t - count : pos - count;
        int at = offset % RING, first = min(RING - at, count);
        if (store)
            tmp += (min(2047, pos) + t - count) * 128;
        if (!count)
            return;
        if (store)
            d2d(cache + at * 128, tmp, first * 256);
        else
            d2d(tmp, cache + at * 128, first * 256);
        if (count > first) {
            if (store)
                d2d(cache, tmp + first * 128, (count - first) * 256);
            else
                d2d(tmp + first * 128, cache, (count - first) * 256);
        }
    }
    void attn(int i, int pos, int t, float *remote) {
        auto &z = L[i];
        bool local = i % 4 != 3;
        int past = local ? min(2047, pos) : pos;
        auto k = local ? sk : z.k, v = local ? sv : z.v;
        mat(z.qg, hidden, p, t);
        if (local) {
            ring(z.k, k, pos, t, false);
            ring(z.v, v, pos, t, false);
        }
        preparekv<<<dim3(t, 17), 64, 0, s>>>(p, q, k + past * 128, v + past * 128, pos, local);
        if (t > DW)
            flashprefill(q, k, v, a, lse, t, past + t, local, s, mode);
        else if (!local) {
            for (int j = 0; j < t; j += 8)
                flashdecode(q + j * A, k, v, a + j * A, lse, min(8, t - j), past + min(t, j + 8), s);
        } else
            for (int j = 0; j < t; j++) {
                int skip = max(0, past + j + 1 - 2048);
                flashdecode(q + j * A, k + skip * 128, v + skip * 128, a + j * A, lse, 1, past + j + 1 - skip,
                            s);
            }
        if (local) {
            ring(z.k, k, pos, t, true);
            ring(z.v, v, pos, t, true);
        }
        activation<false><<<t * A / 256, 256, 0, s>>>(p, a, t * A);
        mat(z.o, a, partial, t, 0, remote);
    }
    void mlp(int i, int t, float *remote) {
        mat(L[i].up, hidden, p, t);
        activation<true><<<(t * F + 255) / 256, 256, 0, s>>>(p, a, t * F);
        mat(L[i].down, a, partial, t, 0, remote);
    }
    void finish(int i, bool ff, int t) {
        auto &z = L[i];
        auto pre = ff ? (i < 51 ? L[i + 1].norm[0] : nullptr) : z.norm[2];
        bool apply = ff && i > 0 && control != 0;
        residual<<<t, 512, 0, s>>>(x, partial, peer[ff], z.norm[ff ? 3 : 1], apply ? nullptr : pre, hidden,
                                   bad);
        if (apply)
            project<<<t, 512, 0, s>>>(x, directions + (i - 1) * H, control, pre, hidden, bad);
    }
    void last(int t, int n) {
        norm<false><<<n, 512, 0, s>>>(x + (t - n) * H, hidden, nullptr, finalw, bad);
        for (int i = 0; i < 4; i++) {
            if (n <= DW) {
                mat(head[i], hidden, p, n);
                CHECK(
                    cudaMemcpy2DAsync(scores + i * (V / 4), V * 4, p, V, V, n, cudaMemcpyDeviceToDevice, s));
            } else
                mat(head[i], hidden, scores + i * (V / 4), n, V);
        }
        logits<<<(n * V + 255) / 256, 256, 0, s>>>(scores, n * V, bad);
        CHECK(cudaMemcpyAsync(cpu, scores, n * V * 4, cudaMemcpyDeviceToHost, s));
    }
} g[2];
#include "draft.cuh"
vector<int> step(const int *ids, int pos, int t, int out, FILE *dump = nullptr) {
    REQ(pos >= 0 && t <= chunk && pos + t <= cap && t > 0 && out <= 128 && out <= t);
    for (int i = 0; i < t; i++) {
        REQ(ids[i] >= 0 && ids[i] < V * 2);
        memcpy(input + i * H, embed + size_t(ids[i]) * H, H * 2);
    }
    for (auto &r : g) {
        r.use();
        r.start(t);
        for (auto &m : media) {
            int first = max(m.start, pos), n = min(m.start + int(m.rows.size() / H), pos + t) - first;
            if (n <= 0)
                continue;
            int at = (first - pos) * H;
            r.h2d(r.x + at, m.rows.data() + (first - m.start) * H, size_t(n) * H * 4);
            vision_input<<<n, 512, 0, r.s>>>(r.x + at, r.hidden + at, r.L[0].norm[0]);
        }
    }
    for (int i = 0; i < 52; i++)
        for (int ff = 0; ff < 2; ff++) {
            for (auto &r : g) {
                r.use();
                auto &other = g[1 - r.id];
                auto dst = tile > 4 && t >= tile * 2 ? other.peer[ff] : nullptr;
                if (ff)
                    r.mlp(i, t, dst);
                else
                    r.attn(i, pos, t, dst);
                if (!dst)
                    CHECK(cudaMemcpyPeerAsync(other.peer[ff], other.id, r.partial, r.id, t * H * 4, r.s));
                CHECK(cudaEventRecord(r.done, dst ? r.link : r.s));
                if (dst)
                    CHECK(cudaStreamWaitEvent(r.s, r.done, 0));
            }
            for (auto &r : g) {
                r.use();
                CHECK(cudaStreamWaitEvent(r.s, g[1 - r.id].done, 0));
                r.finish(i, ff, t);
                if (ff && record_features && i % 12 == 1) {
                    int off = max(0, t - 2048);
                    tap_feature<<<t - off, 256, 0, r.s>>>(r.x + off * H, r.d.feature, r.id, i / 12);
                }
                if (getenv("TRACE")) {
                    int e = r.errors();
                    if (e) {
                        fprintf(stderr, "bad rank=%d layer=%d ff=%d count=%d\n", r.id, i, ff, e);
                        exit(1);
                    }
                }
            }
        }
    if (out)
        for (auto &r : g) {
            r.use();
            r.last(t, out);
        }
    for (auto &r : g) {
        r.use();
        CHECK(cudaGetLastError());
        REQ(r.errors() == 0);
    }
    vector<int> top;
    for (int j = 0; j < out; j++) {
        float best = -INFINITY;
        int token = -1;
        for (auto &r : g) {
            auto b = r.cpu + V * j;
            if (dump)
                REQ(fwrite(b, 4, V, dump) == V);
            auto it = max_element(b, b + V);
            if (*it > best) {
                best = *it;
                token = it - b + r.id * V;
            }
        }
        top.push_back(token);
    }
    return top;
}
// All proposals are tentative. Commit only the greedy target's
// predictions, stopping at the first mismatch. Never advance over a rejection.
vector<int> generate(vector<int> ids, int next, int count, bool spec, bool stop, bool seal) {
    int n = ids.size(), calls = 0, proposed = 0, accepted = 0;
    vector<int> output;
    double start = now();
    unordered_map<uint64_t, int> seen;
    auto key = [&](int e) { return ((uint64_t(ids[e - 3]) << 18) + ids[e - 2]) * 262144 + ids[e - 1]; };
    record_features = spec && draft_enabled;
    if (spec && !draft_enabled)
        for (int j = 3; j < n; j++)
            seen[key(j)] = j;
    while (int(output.size()) < count) {
        output.push_back(next);
        ids.push_back(next);
        cout << "id " << next << endl;
        if ((stop && (next == 200001 || next == 200008)) || output.size() == count)
            break;
        int pos = ids.size() - 1;
        int limit = min({draft_enabled ? width : 4, 64 - pos % 64, count - int(output.size()), cap - pos});
        vector<int> block{next};
        if (record_features)
            block = propose(next, pos, limit);
        else if (spec && ids.size() >= 3) {
            auto it = seen.find(key(ids.size()));
            if (it != seen.end()) {
                for (int j = it->second; j <= pos && block.size() < limit; j++)
                    block.push_back(ids[j]);
            }
            seen[key(ids.size())] = ids.size();
        }
        auto pred = step(block.data(), pos, block.size(), block.size());
        calls++;
        proposed += block.size() - 1;
        next = pred[0];
        for (int j = 1; j < int(block.size()); j++) {
            if (next != block[j] || (stop && (next == 200001 || next == 200008)))
                break;
            accepted++;
            ids.push_back(next);
            output.push_back(next);
            cout << "id " << next << endl;
            if (!draft_enabled && ids.size() >= 3)
                seen[key(ids.size())] = ids.size();
            next = pred[j];
        }
        if (record_features)
            commit_taps(pos, ids.size() - pos);
    }
    record_features = false;
    double elapsed = now() - start;
    fprintf(stderr,
            "decode pos=%d spec=%d width=%d tokens=%zu after_first=%zu calls=%d proposed=%d accepted=%d "
            "time=%.6f tps=%.4f\n",
            n, spec, spec ? (draft_enabled ? width : 4) : 1, output.size(), output.size() - 1, calls,
            proposed, accepted, elapsed, (output.size() - 1) / elapsed);
    if (seal) {
        auto z = step(&ids.back(), ids.size() - 1, 1, 1);
        fprintf(stderr, "KV populated through %zu tokens, next_id=%d nonfinite=0\n", ids.size(), z[0]);
    }
    return output;
}
void transfer_window(vector<unsigned char> &state, bool save) {
    size_t off = 0;
    if (save)
        state.resize(size_t(RING) * 256 * 39 * 4 + (draft_enabled ? size_t(2048) * DK * 2 * 5 * 4 : 0));
    auto transfer = [&](B *b, size_t bytes) {
        REQ(off + bytes <= state.size());
        if (save)
            CHECK(cudaMemcpy(state.data() + off, b, bytes, cudaMemcpyDeviceToHost));
        else
            CHECK(cudaMemcpy(b, state.data() + off, bytes, cudaMemcpyHostToDevice));
        off += bytes;
    };
    for (auto &r : g) {
        r.use();
        for (int i = 0; i < 52; i++)
            if (i % 4 != 3)
                for (auto b : {r.L[i].k, r.L[i].v}) {
                    transfer(b, RING * 256);
                }
        if (draft_enabled)
            for (auto &l : r.d.layer) {
                transfer(l.k, 2048 * DK * 2);
                transfer(l.v, 2048 * DK * 2);
            }
    }

    REQ(off == state.size());
}
#include "vision.cuh"
#include "worker.cuh"
void job(string path, int count, int spec, int stop, string dump) {
    ifstream f(path, ios::binary | ios::ate);
    REQ(f.good());
    long n = f.tellg() / 4;
    f.seekg(0);
    bool branch = (n == 1048576 && n == cap && count == 128 && getenv("FULL_BENCH"));
    REQ(n > 0 && count >= 0 && (n + count <= cap || branch));
    if (branch)
        REQ(n % chunk == 0 && chunk >= 4096 && dump == "-");
    vector<int> ids(n);
    REQ(f.read((char *)ids.data(), 4 * n));
    FILE *out = nullptr;
    if (dump != "-") {
        out = fopen(dump.c_str(), "wb");
        REQ(out && n <= 128);
    }
    vector<unsigned char> state;
    auto snapshot = [&](bool save) { transfer_window(state, save); };
    double start = now();
    int next = 0;
    for (int pos = 0; pos < n;) {
        int t = min<long>(chunk, n - pos);
        if (branch && pos + t == n) {
            // Measure all 1,048,576 prompt tokens, then replay only the final
            // chunk from the preceding SWA checkpoint with room to decode.
            // Global KV for the replayed interval is overwritten before use.
            snapshot(true);
            auto full = step(ids.data() + pos, pos, t, 1);
            double elapsed = now() - start;
            fprintf(stderr, "full_prefill %s %ld/%ld time=%.4f tps=%.3f nonfinite=0 next_id=%d\n",
                    path.c_str(), n, n, elapsed, n / elapsed, full.back());
            snapshot(false);
            n -= count;
            t -= count;
            ids.resize(n);
        }
        record_features = draft_enabled && spec && count > 1 && pos + t > n - 2048;
        auto top = step(ids.data() + pos, pos, t, out ? t : (pos + t == n), out);
        if (record_features)
            commit_taps(pos, t);
        record_features = false;
        if (top.size())
            next = top.back();
        pos += t;
        if (branch && pos == n)
            fprintf(stderr, "replay included in next elapsed value\n");
        double elapsed = now() - start;
        fprintf(stderr, "prefill %s %d/%ld time=%.4f tps=%.3f nonfinite=0\n", path.c_str(), pos, n, elapsed,
                pos / elapsed);
        if (pos == chunk)
            for (auto &r : g) {
                r.use();
                r.mem("run");
            }
    }
    if (out)
        fclose(out);
    if (count > 0) {
        if (spec == 2)
            snapshot(true);
        auto a = generate(ids, next, count, spec == 1, stop, n + count == cap);
        if (spec == 2) {
            snapshot(false);
            cout << "second" << endl;
            auto b = generate(ids, next, count, true, stop, n + count == cap);
            fprintf(stderr, "greedy_equal=%d length=%zu\n", a == b, a.size());
            REQ(a == b);
            if (branch && draft_enabled && getenv("SWEEP_LONG")) {
                int keep = width;
                for (int candidate : {4, 8, 10, 12, 14, 16}) {
                    if (candidate == keep)
                        continue;
                    width = candidate;
                    snapshot(false);
                    cout << "variant " << width << endl;
                    auto other = generate(ids, next, count, true, stop, true);
                    fprintf(stderr, "greedy_equal=%d length=%zu width=%d\n", a == other, a.size(), width);
                    REQ(a == other);
                }
                width = keep;
            }
        }
    }
    for (auto &r : g) {
        r.use();
        r.mem("end");
    }
    cout << "done" << endl;
}
int main(int argc, char **argv) {
    if (argc > 1)
        cap = atoi(argv[1]);
    if (argc > 2)
        chunk = atoi(argv[2]);
    if (argc > 3)
        raw = atoi(argv[3]);
    if (argc > 4)
        mode = atoi(argv[4]);
    if (auto value = getenv("DRAFT_WIDTH"))
        width = atoi(value);
    REQ(width >= 2 && width <= DW);
    if (auto value = getenv("LINK_TILE"))
        tile = atoi(value);
    REQ(tile == 0 || tile == 1024 || tile == 2048 || tile == 4096);
    REQ(chunk >= 128 && chunk <= 12288 && cap > 0 && cap <= 1048576);
    ifstream idx("model.idx");
    Source f;
    while (idx >> f.path >> f.offset >> f.n >> f.k)
        files.push_back(f);
    REQ(files.size() == 627);
    draft_enabled = argc > 5 && atoi(argv[5]);
    if (draft_enabled) {
        ifstream d("draft.idx");
        while (d >> f.path >> f.offset >> f.n >> f.k)
            files.push_back(f);
        REQ(files.size() == 708);
    }
    fprintf(stderr, "communication tile=%d\n", tile);
    fprintf(stderr, "draft width=%d\n", width);
    fprintf(stderr, "proposal=%s\n", draft_enabled ? "DFlash2-BF16" : "prompt-lookup");
    CHECK(cudaSetDevice(0));
    CHECK(cudaFree(nullptr));
    CHECK(cudaSetDevice(1));
    CHECK(cudaFree(nullptr));
    for (int i = 0; i < 2; i++) {
        CHECK(cudaSetDevice(i));
        CHECK(cudaDeviceEnablePeerAccess(1 - i, 0));
    }
    double t = now();
    CHECK(cudaHostAlloc(&input, chunk * H * 2, cudaHostAllocPortable));
    CHECK(cudaHostAlloc(&embed, size_t(V) * 4 * H, cudaHostAllocPortable));
    files[0].read(embed);
    thread other([] { g[1].init(1); });
    g[0].init(0);
    other.join();
    fprintf(stderr, "ready seconds=%.4f raw=%d cap=%d chunk=%d p2p=1\n", now() - t, raw, cap, chunk);
    if (argc > 6 && string(argv[6]) == "rpc") {
        REQ(draft_enabled && chunk >= 4096);
        return worker();
    }
    cout << "ready" << endl;
    string path, dump;
    int count, spec, stop;
    while (cin >> path >> count >> spec >> stop >> dump) {
        if (path == "WIDTH") {
            REQ(count >= 2 && count <= DW);
            width = count;
            fprintf(stderr, "draft width=%d\n", width);
            continue;
        }
        if (path == "TUNE") {
            REQ(count == 0 || count == 1024 || count == 2048 || count == 4096);
            tile = count;
            fprintf(stderr, "communication tile=%d\n", tile);
            continue;
        }
        if (path == "SP") {
            control = count;
            continue;
        }
        job(path, count, spec, stop, dump);
    }
}
