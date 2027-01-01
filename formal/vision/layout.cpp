// Execute the encoder's ordinary C++ loops on the host. No CUDA or model.
// The reference supplies strides in the permuted *padded* HF tensor.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <iostream>
#include <fstream>
#include <functional>
#include <type_traits>
#include <stdexcept>
#include <sstream>
#include <vector>
using namespace std;
#include "constants.inc"

static void require(bool value, const char *message) {
    if (!value)
        throw runtime_error(message);
}

#include "packing.hpp"

static void grid(int h, int w, int side, int sy, int iy, int sx, int ix) {
#include "order.inc"
    require(n == h * w && cells * 4 == n && int(order.size()) == n, "grid dimensions");
    vector<int> inverse(n, -1), cuts;
    int prev = -1, last_window = -1;
    for (int t = 0; t < n; ++t) {
        int row = order[t];
        require(0 <= row && row < n && inverse[row] == -1, "permutation");
        inverse[row] = t;
        int y = row / w, x = row % w;
        int rank = (y / side) * sy + (y % side) * iy + (x / side) * sx + (x % side) * ix;
        // Removing -100 sentinels is a stable filter. Strict rank order and
        // bijection determine the result uniquely, including ragged edges.
        require(rank > prev, "padded raster order");
        prev = rank;
        int window = rank / (side * side);
        if (window != last_window)
            cuts.push_back(t);
        last_window = window;
    }
    for (int row = 0; row < n; ++row)
        require(inverse[row] >= 0 && order[inverse[row]] == row, "argsort");
    cuts.push_back(n);
    // An all-padding window contributes a duplicate cumsum entry. Its
    // removal by unique_consecutive is exactly the change-of-window rule.
    require(cuts == windows, "window boundaries");

    for (bool full : {false, true}) {
        struct {
            bool full;
        } groups[] = {{full}};
        int i = 0, r = 0, q = 0, k = 1, v = 2, z = 3;
        vector<int> calls{0};
        auto attend = [&](int, int query, int key, int value, int out, int count) {
            int base = calls.back() * D;
            require(query == base && key == base + 1 && value == base + 2 && out == base + 3,
                    "segment operands");
            calls.push_back(calls.back() + count);
        };
#include "dispatch.inc"
        require(calls == (full ? vector<int>{0, n} : cuts), "attention domain");
    }
}

// Interpret the production query loop and launch dimensions. GEMMs are
// observed at their interfaces, with distinct symbolic pointer offsets.
struct Rank {
    int handle = 0;
    static constexpr size_t wbuf = 37;
    static constexpr int s = 23;
};

enum { CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT };
template <class Call> static void check_call(Call f) {
    if constexpr (is_void_v<decltype(f())>)
        f();
    else
        require(f() == 0, "rejected Lt plan");
}
#define BL(expr) check_call([&] { return (expr); })
#include "lt.hpp"
template <int Threads, int Items>
static void softmax(int blocks, int threads, int rows, int &launched, int n, int packs = 0) {
    ++launched;
    int lanes = n <= 2048 ? 32 : 1024;
    int count = n <= 512 ? 16 : n <= 1024 ? 32 : n <= 2048 ? 64 : 16;
    require(Threads == lanes && Items == count && threads == (lanes == 32 ? 128 : 1024) &&
                blocks * (threads / lanes) == 16 * rows && n <= lanes * count,
            "softmax coverage");
    // Count four-wide passes from the FP32 row size.
    int expected = (n + 1023) / 1024 < 10 ? 0 : n < 12256 ? 3 : n / 4096;
    require(packs == expected, "softmax group");
}

struct Coverage {
    int calls = 0, overlapping = 0, repeated = 0;
};

static void tiles(int n, Coverage &coverage, Failure failure = None) {
    lt = {};
    lt.n = n;
    lt.failure = failure;
    Rank r;
    float one = 1, zero = 0;
    int q = 0, k = 1, v = 2, out = 3, prob = 4;
    int first = 0, active = 0, launched = 0, covered = 0;
    const int width = n <= 3072 ? n : 256;
    vector<int> writes(n);
    auto commit = [&](int dst) {
        require(launched == 1 && active == width, "softmax count");
        require(dst == out + first * D, "overlap destination");
        ++coverage.calls;
        coverage.overlapping += first < covered;
        for (int i = 0; i < active; ++i) {
            int query = first + i;
            require(writes[query] == int(query < covered), "overlap multiplicity");
            coverage.repeated += writes[query];
            ++writes[query];
        }
        covered = first + active;
        active = launched = 0;
    };
    lt.submit = [&](int values, int probabilities, int dst) {
        require(n > 3072 && values == v && probabilities == prob, "Lt source");
        commit(dst);
    };
    auto cublasGemmStridedBatchedEx = [&](int, int ta, int tb, int a, int b, int c, float *alpha, int x,
                                          int tx, int ldx, int sx, int y, int ty, int ldy, int sy,
                                          float *beta, int z, int tz, int ldz, int sz, int batches,
                                          int compute, int) {
        require(*alpha == 1 && *beta == 0 && tx == CUDA_R_16BF && ty == tx && tz == tx &&
                    compute == CUBLAS_COMPUTE_32F && batches == 16 && tb == CUBLAS_OP_N,
                "batched precision");
        if (!active) {
            // A full last tile may overwrite the previous tile's suffix.
            // The actual Q and destination coordinates must still agree.
            first = n - covered < width ? n - width : covered;
            active = b;
            require(covered < n && ta == CUBLAS_OP_T && a == n && b == width && first + b <= n && c == HD &&
                        x == k && y == q + first * D && z == prob && ldx == D && ldy == D && ldz == n &&
                        sx == HD && sy == HD && sz == n * width,
                    "QK domain");
            size_t bytes = 16 * sz * sizeof(B);
            require(bytes <= (n <= 3072 ? 288u : 128u) * 1024 * 1024, "score capacity");
        } else {
            require(n <= 3072 && ta == CUBLAS_OP_N && a == HD && b == active && c == n && x == v &&
                        y == prob && ldx == D && ldy == n && ldz == D && sx == HD && sy == n * active &&
                        sz == HD,
                    "PV domain");
            commit(z);
        }
    };
#include "tiles.inc"
    require(covered == n && !active && !launched, "query coverage");
    require(n <= 3072 ? !lt.selected : lt.calls == (n + 255) / 256, "Lt coverage");
    int tail = n % width;
    for (int i = 0; i < n; ++i)
        require(writes[i] == 1 + int(tail && n - width <= i && i < n - tail), "query coverage");
}
#undef BL

// The two factors are separable. Exercise all possible axis lengths
// and indices, fixing the other axis to two to detect swapped divisors.
static void interpolation() {
    static_assert(numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    int count = 0;
    for (int size = 2; size <= MAXN / 2; size += 2)
        for (int index = 0; index < size; ++index) {
#include "axis.inc"
            const int low = int(floorf(reference));
            for (bool along_y : {false, true}) {
                int h = along_y ? size : 2, w = along_y ? 2 : size;
                int row = along_y ? index * w + 1 : w + index;
#include "coords.inc"
                require((along_y ? y : u) == reference && (along_y ? r : c) == low, "half-pixel coordinates");
                for (int a = 0; a < 2; ++a) {
                    int b = a;
#include "weight.inc"
                    float hat = max(0.f, 1.f - fabsf(reference - low - a));
                    require((along_y ? vertical : horizontal) == hat, "interpolation weights");
                }
            }
            ++count;
        }
    require(count == 16781312, "axis coverage");
    cout << "COVER " << count << " axis positions in each direction, two bilinear taps each\n";
}

// Count actual loads before the RMS sum. Do not simulate the CUDA reduction.
static float __fmul_rn(float x, float y) {
    return x * y;
}
static void rms_terms() {
    constexpr int H = 6656;
    struct {
        int seen[H] = {};
        float operator[](int i) {
            require(0 <= i && i < H && ++seen[i] == 1, "RMS address");
            return 0.f;
        }
    } projection;
    int at = 0;
    for (int cells = 1; cells <= 1048576; ++cells) {
#include "rms_threads.inc"
        require(threads == 32 || threads == 64 || threads == 128 || threads == 256 || threads == 512,
                "RMS launch");
        if (cells > 16) {
            require(threads == 32, "packed RMS width");
            continue;
        }
        struct {
            int x;
        } blockDim{threads};
        fill_n(projection.seen, H, 0);
        for (int lane = 0; lane < threads; lane++) {
#include "rms_load.inc"
        }
        require(count(projection.seen, projection.seen + H, 1) == H, "RMS term coverage");
    }
}

int main(int argc, char **argv) {
    static_assert(D == 1536 && HD == 96 && D == 16 * HD && MAXN == 16384);
    int h, w, side, sy, iy, sx, ix, grids = 0, positions = 0;
    try {
        if (argc == 2)
            binary_payloads(argv[1]);
        weight_banks();
        packed_cases();
        rms_terms();
        interpolation();
        Coverage coverage;
        for (int n = 4; n <= MAXN; n += 4)
            tiles(n, coverage);
        for (Failure fault : {NoChoice, InvalidChoice, ShortRead, SplitK, Rejected, TooLarge, CallError}) {
            try {
                tiles(3080, coverage, fault);
                throw runtime_error("accepted invalid Lt plan");
            } catch (const runtime_error &e) {
                require(string(e.what()) == "rejected Lt plan" && !lt.calls, "Lt failure guard");
            }
        }
        require(coverage.calls == 128896 && coverage.overlapping == 3276 && coverage.repeated == 419328,
                "tile totals");
        cout << "MATCH 3328 full and tiled Lt plans, seven invalid plans rejected before dispatch\n";
        cout << "COVER " << coverage.calls << " query tiles, " << coverage.overlapping
             << " anchored overlaps, " << coverage.repeated << " rewritten rows\n";
        while (cin >> h >> w >> side >> sy >> iy >> sx >> ix) {
            grid(h, w, side, sy, iy, sx, ix);
            ++grids;
            positions += h * w;
        }
        require(grids == 34720 && positions == 301345984, "incomplete grid domain");
        cout << "COVER " << grids << " grids, " << positions << " positions, both attention modes, "
             << MAXN / 4 << " key lengths\n";
    } catch (const exception &exc) {
        cerr << exc.what() << '\n';
        return 1;
    }
}
