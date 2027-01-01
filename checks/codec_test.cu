// Run from a prepared model directory. This uses only CUDA device 0, with no service or peer access.
// nvcc -O3 -std=c++17 -arch=sm_89 -allow-unsupported-compiler checks/codec_test.cu -o build/codec_test
// ./build/codec_test model.idx draft.idx      (omit arguments for synthetic boundary cases only)
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "../cuda/codec.cuh"

#define REQUIRE(test)                                                                                        \
    do {                                                                                                     \
        if (!(test)) {                                                                                       \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #test);                                    \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)
#define CUDA(cmd)                                                                                            \
    do {                                                                                                     \
        cudaError_t e = (cmd);                                                                               \
        if (e != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e));                           \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)
using Words = std::vector<unsigned short>;
struct Buffer {
    unsigned char *ptr;
    explicit Buffer(size_t bytes) { CUDA(cudaMalloc(&ptr, bytes)); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { CUDA(cudaFree(ptr)); }
};
template <int T> void compare_mv(Matrix raw, Matrix packed, const uint4 *x, float *y) {
    mv<T, false><<<(raw.n + 3) / 4, 128>>>(raw, x, y);
    mv<T, true><<<(raw.n + 3) / 4, 128>>>(packed, x, y + raw.n * T);
    size_t bytes = size_t(raw.n) * T * sizeof(float);
    std::vector<float> out(raw.n * T * 2);
    CUDA(cudaMemcpy(out.data(), y, bytes * 2, cudaMemcpyDeviceToHost));
    REQUIRE(!std::memcmp(out.data(), out.data() + raw.n * T, bytes));
    if constexpr (T < 16)
        compare_mv<T + 1>(raw, packed, x, y);
}

void check(const char *name, const Words &w, int k, int expected_errors = 0, int expected_spills = -1,
           bool gemv = false) {
    REQUIRE(k > 0 && k % 256 == 0 && !w.empty() && w.size() % k == 0 && w.size() <= size_t(25256) * 6656);
    int n = w.size() / k, blocks = w.size() / 256, grid = (blocks + 3) / 4;
    Matrix packed{nullptr, n, k, true};
    Buffer src(w.size() * 2), dst(w.size() * 2), store(packed.bytes()), counters(2 * sizeof(int));
    Matrix raw{src.ptr, n, k, false};
    packed.data = store.ptr;
    int *bad = reinterpret_cast<int *>(counters.ptr), status[2];
    CUDA(cudaMemcpy(src.ptr, w.data(), raw.bytes(), cudaMemcpyHostToDevice));
    CUDA(cudaMemset(bad, 0, sizeof(status)));
    encode<<<grid, 128>>>((const unsigned short *)src.ptr, store.ptr, blocks, bad);
    CUDA(cudaMemcpy(status, bad, sizeof(status), cudaMemcpyDeviceToHost));
    int spills = status[1];
    REQUIRE(status[0] == expected_errors && (expected_spills < 0 || spills == expected_spills));
    if (status[0]) {
        CUDA(cudaMemset(bad, 0, sizeof(status)));
        CUDA(cudaMemcpy(dst.ptr, src.ptr, raw.bytes(), cudaMemcpyDeviceToDevice));
    } else {
        unpack<true><<<grid, 128>>>(store.ptr, blocks, (uint4 *)src.ptr, bad);
        unpack<false><<<grid, 128>>>(store.ptr, blocks, (uint4 *)dst.ptr, nullptr);
    }
    CUDA(cudaMemcpy(status, bad, sizeof(status), cudaMemcpyDeviceToHost));
    REQUIRE(!status[0] && !status[1]);
    {
        Words decoded(w.size());
        CUDA(cudaMemcpy(decoded.data(), dst.ptr, raw.bytes(), cudaMemcpyDeviceToHost));
        REQUIRE(w == decoded);
    }
    if (gemv) {
        REQUIRE(!expected_errors);
        Words x(k * 16);
        for (size_t i = 0; i < x.size(); i++)
            x[i] = (0x3b00u + ((i * 1177 + 241) & 1023)) | ((i * 67u & 128) << 8);
        Buffer in(x.size() * 2), out(size_t(n) * 32 * sizeof(float));
        CUDA(cudaMemcpy(in.ptr, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        compare_mv<1>(raw, packed, (const uint4 *)in.ptr, (float *)out.ptr);
    }
    std::printf("PASS %s words=%zu spills=%d overflow=%d gemv_widths=%d\n", name, w.size(), spills,
                expected_errors, gemv ? 16 : 0);
}

void boundaries() {
    Words all(65536);
    for (unsigned i = 0; i < 65536; i++)
        all[i] = i;
    check("all-BF16", all, 256, 2 * (127 - 70), 0);
    Words w(1024 * 256, 0xbf45);
    for (int i = 0; i < 1024; i++)
        w[256 * i + i % 256] = 0x3003;
    check("1024-inline", w, 256, 0, 0);
    for (int i = 0; i < 1024; i++)
        w[256 * i + (i + 1) % 256] = 0xafe1;
    check("1024-spills", w, 256, 512, 1024);
    w.resize(512 * 256);
    check("1024-escapes", w, 256, 0, 512);
    w.assign(5 * 256, 0xbf45);
    for (int i = 0; i < 5; i++)
        w[256 * i + 255] = 0xaf00;
    check("deep-last-position", w, 256, 0, 5);
    std::fill_n(w.begin(), 7, 0);
    check("eight-escapes", w, 256, 1, 4);
}

struct Source {
    std::string file;
    size_t offset;
    int n, k;
};
std::vector<Source> index_file(const char *path, size_t min_size) {
    std::ifstream file(path);
    std::vector<Source> index;
    Source s;
    while (file >> s.file >> s.offset >> s.n >> s.k)
        index.push_back(s);
    REQUIRE(file.eof() && index.size() >= min_size);
    return index;
}
// Read a rank-zero slice with the same row, column or head splits used by Rank::load.
void actual(const char *name, const std::vector<Source> &idx, int start, int parts, int rowsplit = 2,
            int colsplit = 1, int part = 0) {
    Words w;
    int k = idx.at(start).k / colsplit;
    for (int j = 0; j < parts; j++) {
        auto &s = idx.at(start + j);
        REQUIRE(s.n > 0 && s.n % rowsplit == 0 && s.k == k * colsplit && k > 0 && part >= 0 &&
                part < rowsplit);
        size_t rows = s.n / rowsplit, words = rows * s.k;
        REQUIRE(words <= size_t(25256) * 6656);
        std::ifstream f(s.file, std::ios::binary);
        f.seekg(s.offset + words * part * 2);
        size_t old = w.size();
        w.resize(old + words);
        REQUIRE(f.read(reinterpret_cast<char *>(w.data() + old), words * 2));
        if (colsplit != 1) {
            for (size_t r = 1; r < rows; r++)
                std::memmove(w.data() + old + r * k, w.data() + old + r * s.k, k * 2);
            w.resize(old + rows * k);
        }
    }
    check(name, w, k, 0, -1, true);
}
int main(int argc, char **argv) {
    REQUIRE(argc <= 3);
    boundaries();
    if (argc > 1) {
        auto main = index_file(argv[1], 627);
        actual("qg", main, 6, 4);
        actual("out", main, 10, 1, 1, 2);
        actual("up", main, 11, 2);
        actual("down", main, 13, 1, 1, 2);
        actual("head", main, 626, 1, 8, 1, 2);
    }
    if (argc > 2)
        actual("draft-conv", index_file(argv[2], 6), 5, 1, 1);
}
