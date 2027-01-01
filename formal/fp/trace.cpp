// Compile the actual CUDA arithmetic with terms in place of FP values.
// verify.py supplies the generated includes in a temporary directory.
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Index {
    int x, y;
} blockIdx{}, threadIdx{}, blockDim{}, gridDim{};
#define __device__
#define __host__
#define __constant__
#define __global__
#define __forceinline__ inline
#define __shared__ static
void __syncthreads() {}

// Execute the actual warpsum and bsum on disjoint sets. On sweep k the
// first k shuffles are valid for all lanes. The last sweep also sees the
// completed warp leaders in shared storage.
bool taking_max = false;
struct Bag {
    std::bitset<512> lanes;
    Bag() = default;
    Bag(float zero) {
        if (zero != (taking_max ? -INFINITY : 0.f))
            throw std::runtime_error("bad reduction pad");
    }
    void operator+=(Bag b) {
        if ((lanes & b.lanes).any())
            throw std::runtime_error("duplicated reduction input");
        lanes |= b.lanes;
    }
};
Bag operator+(Bag a, Bag b) {
    if (taking_max)
        throw std::runtime_error("added while reducing max");
    a += b;
    return a;
}
Bag fmaxf(Bag a, Bag b) {
    if (!taking_max)
        throw std::runtime_error("max while reducing sum");
    a += b;
    return a;
}
Bag shuffle[2][10][512];
int sweep, step;
Bag __shfl_xor_sync(unsigned mask, Bag a, int off) {
    int i = threadIdx.x;
    if (mask != 0xffffffffu || off < 1 || off >= 32 || step >= 10)
        throw std::runtime_error("unsupported shuffle");
    shuffle[sweep % 2][step][i] = a;
    return shuffle[1 - sweep % 2][step++][i ^ off];
}
Bag __shfl_sync(unsigned mask, Bag a, int source) {
    int i = threadIdx.x;
    if (mask != 0xffffffffu || source != 0 || step >= 10)
        throw std::runtime_error("unsupported broadcast");
    shuffle[sweep % 2][step][i] = a;
    return shuffle[1 - sweep % 2][step++][i / 32 * 32];
}
#define float Bag
#include "reducers.inc"
#undef float
void check_reduction(int n, bool maximum = false) {
    taking_max = maximum;
    blockDim.x = n;
    for (auto &side : shuffle)
        for (auto &op : side)
            for (auto &lane : op)
                lane.lanes.reset();
    for (sweep = 0; sweep <= 11; ++sweep)
        for (int i = 0; i < n; ++i) {
            step = 0;
            threadIdx.x = i;
            Bag incoming;
            incoming.lanes.set(i);
            Bag result = n != 256  ? bsum(incoming)
                         : maximum ? reduction::block_reduce<true>(incoming)
                                   : reduction::block_reduce<false>(incoming);
            if (step != (n == 256 ? 9 : 10) || (sweep == 11 && result.lanes.count() != unsigned(n)))
                throw std::runtime_error("incorrect block reduction coverage");
        }
}

using std::string;
using std::to_string;
struct Expr {
    string term;
    // Only flatten the + tree directly underneath a designated reduction.
    std::vector<string> leaves;
    char fold = 0;
    Expr() : term("uninitialized") {}
    explicit Expr(string s) : term(std::move(s)) {}
    Expr(float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(v));
        term = "#" + to_string(bits);
    }
    void append_to(std::vector<string> &out, char kind = '+') const {
        if (fold != kind)
            out.push_back(term);
        else
            out.insert(out.end(), leaves.begin(), leaves.end());
    }
    void operator+=(const Expr &v);
    void operator*=(const Expr &v);
};
Expr binary(string name, const Expr &a, const Expr &b) {
    return Expr(name + "(" + a.term + "," + b.term + ")");
}
Expr operator+(const Expr &a, const Expr &b) {
    Expr result = binary("+", a, b);
    result.fold = '+';
    a.append_to(result.leaves);
    b.append_to(result.leaves);
    return result;
}
Expr operator-(const Expr &a) {
    return Expr("-" + a.term);
}
Expr operator-(const Expr &a, const Expr &b) {
    return a + (-b);
}
Expr operator*(const Expr &a, const Expr &b) {
    return binary("*", a, b);
}
Expr operator/(const Expr &a, const Expr &b) {
    return binary("/", a, b);
}
void Expr::operator+=(const Expr &v) {
    *this = *this + v;
}
void Expr::operator*=(const Expr &v) {
    *this = *this * v;
}
Expr __fadd_rn(Expr a, Expr b) {
    return a + b;
}
Expr __fmul_rn(Expr a, Expr b) {
    return a * b;
}
Expr __fsub_rn(Expr a, Expr b) {
    return a - b;
}
Expr fmaf(Expr a, Expr b, Expr acc) {
    Expr result("fma(" + a.term + "," + b.term + "," + acc.term + ")");
    result.fold = '+';
    acc.append_to(result.leaves);
    result.leaves.push_back(binary("fma_term", a, b).term);
    return result;
}
Expr fmaxf(Expr a, Expr b) {
    Expr result = binary("max", a, b);
    result.fold = '^';
    a.append_to(result.leaves, '^');
    b.append_to(result.leaves, '^');
    return result;
}
Expr rsqrtf(Expr x) {
    return Expr("rsqrt(" + x.term + ")");
}
Expr cosf(Expr x) {
    return Expr("cos(" + x.term + ")");
}
Expr sinf(Expr x) {
    return Expr("sin(" + x.term + ")");
}
Expr expf(Expr x) {
    return Expr("exp(" + x.term + ")");
}
Expr tanhf(Expr x) {
    return Expr("tanh(" + x.term + ")");
}
struct __nv_bfloat16 {
    Expr value;
    __nv_bfloat16() = default;
    __nv_bfloat16(Expr x) : value(x.term.rfind("b(", 0) == 0 ? x.term : "b(" + x.term + ")") {}
    operator Expr() const { return value; }
};
__nv_bfloat16 __float2bfloat16_rn(Expr x) {
    return x;
}
// Restrict the trace to the successfully completed, finite path.
bool operator>(Expr, int) {
    return true;
}
bool isfinite(Expr) {
    return true;
}
void atomicAdd(int *, int) {
    throw std::runtime_error("kernel flagged bad input");
}

string stage;
int ordinal;
void emit(const string &key, const Expr &x) {
    std::cout << stage << "." << key << " " << x.term << "\n";
}
Expr bsum(Expr x) {
    string name = "sum" + to_string(ordinal++);
    std::vector<string> leaves;
    x.append_to(leaves);
    for (auto &t : leaves)
        if (t != "#0")
            emit(name, Expr(t)); // zero-initialized local partials
    return Expr(name);
}
struct float2 {
    Expr x, y;
};
string partition;
template <bool Max> Expr block_reduce(Expr x) {
    string name = partition + (Max ? "peak" : "denom");
    std::vector<string> leaves;
    x.append_to(leaves, Max ? '^' : '+');
    for (auto &t : leaves)
        if (t != (Max ? Expr(-INFINITY).term : "#0"))
            emit(name, Expr(t));
    return Expr(name);
}
struct Position {};
Expr operator+(Position, int row) {
    if (row)
        throw std::runtime_error("expected a single row");
    return Expr("position");
}

#define float Expr
#include "ops.inc"
#undef float

template <class T> std::vector<T> inputs(string name, int n) {
    std::vector<T> values;
    for (int i = 0; i < n; ++i)
        values.emplace_back(Expr(name + to_string(i)));
    return values;
}
template <class T> void outputs(string name, const std::vector<T> &values) {
    for (size_t i = 0; i < values.size(); ++i)
        emit(name + to_string(i), values[i]);
}
template <class Fn> void launch(string label, int width, int n, Fn fn) {
    stage = std::move(label);
    blockDim.x = width;
    for (int i = 0; i < n; ++i) {
        blockIdx.x = i / width;
        threadIdx.x = i % width;
        ordinal = 0;
        fn();
    }
}
void attention(int segments, bool masked = false, bool skip_empty = false) {
    using namespace native_attn;
    static_assert(threads == 256 && stripe == 4096 && lanes == 8);
    int width = skip_empty ? 2080 : masked ? 2064 : stripe * segments;
    Batch batch{skip_empty ? 2066 : masked ? 2050 : width - 1, 1, width, masked, false};
    auto data = inputs<B>("dot", width);
    std::vector<Expr> part(segments);
    float2 stats;
    string path = skip_empty ? "swa" : masked ? "local" : segments == 1 ? "short" : "split";
    auto reduce = [&](auto kernel) {
        for (int i = 0; i < segments; ++i) {
            blockIdx.y = i;
            partition = segments == 1 ? "" : "s" + to_string(i);
            launch(path, threads, threads, [&] { kernel(data.data(), batch, &stats, part.data()); });
        }
        partition.clear();
    };
    if (skip_empty)
        reduce(softmax<All, true>);
    else if (segments == 1)
        reduce(softmax<All>);
    else {
        reduce(softmax<Peak>);
        launch(path, threads, threads, [&] { merge_stats<true>(&stats, part.data(), segments); });
        reduce(softmax<Sum>);
        launch(path, threads, threads, [&] { merge_stats<false>(&stats, part.data(), segments); });
        reduce(softmax<Normalize>);
    }
    outputs("p", data);
}

void aligned_swa() {
    using namespace native_attn;
    // Keep one physical row at a time. Its softmax interval must equal
    // that of the original 256-row tile, independently of GEMM padding.
    Batch tile{2047, 256, 2304, true, false};
    for (int j : {0, 255}) {
        Batch row{tile.past + j, 1, tile.stride, true, false};
        if (row.begin(0) != tile.begin(j) || row.length(0) != tile.length(j))
            throw std::runtime_error("SWA row mapping");
        auto data = inputs<B>("dot", row.stride);
        data.back() = B(Expr("next_kv_dot"));
        blockIdx.y = 0;
        launch("aligned" + to_string(j), threads, threads,
               [&] { softmax<All, true>(data.data(), row, nullptr, nullptr); });
        outputs("p", data);
    }
}
// Exercise the fused kernels on a real long-row shape. The inlined PTX
// contractions are cuts. fused.py checks the associated register maps.
void long_attention() {
    using namespace native_attn;
    constexpr int segments = 17, end = segments * stripe, tiles = end / 64;
    Batch batch{end - 1, 1, end, false, true};
    auto data = inputs<B>("dot", end);
    auto part = inputs<Expr>("tile", tiles);
    float2 stats;
    stage = "long";
    for (int key = 0; key < end; key += lanes) {
        Pack p = read8(data.data() + key);
        Expr peak(-INFINITY);
        for (int l = 0; l < lanes; ++l) {
#define float Expr
#include "long_score.inc"
#undef float
        }
        for (const auto &term : peak.leaves)
            if (term != Expr(-INFINITY).term)
                emit("tile" + to_string(key / 64), Expr(term));
        write8(data.data() + key, p);
    }
    launch("long", threads, threads, [&] { merge_dot_peaks(&stats, part.data(), tiles); });
    gridDim.y = segments;
    for (int j = 0; j < segments; ++j) {
        blockIdx.y = j;
        // sum_logits maps CTA j to this logical 4096-key stripe.
        partition = "s" + to_string(segments - 1 - j);
        launch("long", threads, threads, [&] { sum_logits(data.data(), batch, &stats, part.data()); });
    }
    partition.clear();
    // Identify the physical slots before flattening the merge. A permutation
    // preserves the multiset but could silently change the FP32 addition tree.
    for (int i = 0; i < segments; ++i)
        part[i] = Expr("slot" + to_string(i) + "(" + part[i].term + ")");
    launch("long", threads, threads, [&] { merge_stats<false>(&stats, part.data(), segments); });
    for (int key = 0; key < end; key += lanes) {
        Pack a = read8(data.data() + key), p;
        const float2 *stat = &stats;
        constexpr int i = 0;
        for (int l = 0; l < lanes; ++l) {
#define float Expr
#include "long_value.inc"
#undef float
            emit("p" + to_string(key + l), p.x[l]);
        }
    }
}
#include "prefill.hpp"
#include "panel.hpp"
#include "long_layout.hpp"
#include "schedule.hpp"
#include "mv.hpp"
int main() {
    std::ios::sync_with_stdio(false);
    check_reduction(512);
    check_reduction(64);
    check_reduction(256);
    check_reduction(256, true);
    for (int k : {H, A, F})
        narrow::check<16>(k);
    static_assert(H == 6656 && A == 2048 && G == 4352 && F == 9984 && V == 101024);
    auto gain = inputs<B>("g", H), post = inputs<B>("post", H);
    auto left = inputs<Expr>("left", H), right = inputs<Expr>("right", H), dir = inputs<Expr>("v", H);
    for (string op : {"embed", "final", "residual", "terminal", "sp", "sp_final", "vision"}) {
        auto x = inputs<B>("x", H);
        auto out = inputs<B>("e", H);
        B *pre = op == "terminal" || op == "sp_final" ? nullptr : gain.data();
        launch(op, 512, 512, [&] {
            if (op == "embed")
                norm<true>(x.data(), out.data(), out.data(), pre, nullptr);
            else if (op == "final")
                norm<false>(x.data(), out.data(), nullptr, pre, nullptr);
            else if (op == "vision")
                vision_input(x.data(), out.data(), pre);
            else if (op == "sp" || op == "sp_final")
                project(x.data(), dir.data(), Expr("scale"), pre, out.data(), nullptr);
            else
                residual(x.data(), left.data(), right.data(), post.data(), pre, out.data(), nullptr);
        });
        outputs("x", x);
        outputs("out", out);
    }
    auto draft = inputs<Expr>("draft", H);
    std::vector<B> normalized(H);
    launch("draft", 512, 512,
           [&] { norm<false>(draft.data(), normalized.data(), nullptr, gain.data(), nullptr); });
    outputs("x", draft);
    outputs("out", normalized);
    auto p = inputs<Expr>("p", 2 * F);
    for (int i = 0; i < 64; ++i)
        freq[i] = Expr("freq" + to_string(i));
    for (bool local : {false, true}) {
        std::vector<B> q(A), k(128), v(128);
        for (int h = 0; h < 17; ++h) {
            blockIdx.y = h;
            launch((local ? "rope" : "nope") + to_string(h), 64, 64,
                   [&] { preparekv(p.data(), q.data(), k.data(), v.data(), Position{}, local); });
            for (int i = 0; i < 128; ++i)
                emit("head" + to_string(i), h < 16 ? q[h * 128 + i] : k[i]);
            if (h == 16)
                outputs("v", v);
        }
    }
    auto attn = inputs<B>("a", A);
    launch("gate", 256, A, [&] { activation<false>(p.data(), attn.data(), A); });
    outputs("out", attn);
    std::vector<B> product(F);
    launch("mlp", 256, F, [&] { activation<true>(p.data(), product.data(), F); });
    outputs("out", product);
    auto score = inputs<Expr>("logit", 1);
    launch("lm", 256, 1, [&] { logits(score.data(), 1, nullptr); });
    outputs("out", score);
    stage = "attn";
    Expr z = native_attn::scaled(B(Expr("dot")));
    Expr e = native_attn::weight(z, Expr("peak"));
    emit("score", z);
    emit("weight", e);
    emit("p", native_attn::probability(e, Expr("denom")));
    attention(1);
    attention(1, true);
    attention(1, true, true);
    aligned_swa();
    attention(2);
    long_attention();
    replay::trace();
    panel_map::check();
    long_layout::check();
    for (int strength : {0, 1})
        for (int rows : {1, 17})
            dispatch::Rank{}.run(strength, rows);
}
