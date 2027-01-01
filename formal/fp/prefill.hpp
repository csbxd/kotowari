// Interpret one 64-key interval of the production score-free path. The
// three passes differ in step width; the same head/key names must recur.
// prefill.py verifies these coordinates, masks, and the peak rewrite.
namespace replay {
using namespace native_attn;
enum Stage { PeakOnly, Denominator, Output };

// Run the original host dispatcher on each possible stripe count.
// The captured events include the order of the three global merges.
struct Schedule {
    using B = unsigned short;
    using cudaStream_t = int;
    struct float2 {
        float x, y;
    };
    int index = 0;
    void note(const string &name) { emit(to_string(index++), Expr(name)); }
    template <Stage Mode, int Rows, int Step>
    void dispatch(const B *, const B *, const B *, const float2 *stats, float *, Batch, int, int) {
        if ((stats == nullptr) != (Mode == PeakOnly))
            throw std::runtime_error("incorrect prefill statistics dependency");
        string operation = Mode == PeakOnly ? "peak" : Mode == Denominator ? "sum" : "pv";
        note(operation + to_string(Rows) + "x" + to_string(Step));
    }
    template <bool Peak> void merge_stats(float2 *, float *, int) { note(Peak ? "merge_peak" : "merge_sum"); }
    void merge_values(B *, float *, Batch, int) { note("merge_pv"); }
#include "replay_run.inc"
};

struct Accum16 {
    float2 pair[4];
};
struct Matrix16 {
    unsigned x[4]{};
};
std::vector<Expr> halfwords;
unsigned __bfloat16_as_ushort(B b) {
    halfwords.emplace_back(b);
    return unsigned(halfwords.size() - 1);
}

template <Stage Mode, int Step, bool Full = false>
void panel(int lane, int key, int valid_end, const float2 *stats) {
    constexpr int row = 0, m = 16, tiles = Step / 16;
    Expr r[2] = {0, 0}, peak[2], denom[2];
    Accum16 dot[tiles];
    halfwords.clear();
    // The PTX C/D register map for two adjacent m16n8k16 instructions.
    auto head = [&](int j) { return lane / 4 + j % 2 * 8; };
    auto first = [&](int t, int j) { return key + 16 * t + 2 * (lane % 4) + j / 2 * 8; };
    for (int t = 0; t < tiles; ++t)
        for (int j = 0; j < 4; ++j) {
            string prefix = "d" + to_string(head(j)) + "_";
            dot[t].pair[j] = {Expr(prefix + to_string(first(t, j))),
                              Expr(prefix + to_string(first(t, j) + 1))};
        }
#define float Expr
#include "replay_stats.inc"
#include "replay_mask.inc"
    for (int t = 0; t < tiles; ++t) {
        Matrix16 prob;
#include "replay_lane.inc"
        if constexpr (Mode == Output) {
            // Consume the same two halves as operand A in the following PV MMA.
            for (int j = 0; j < 4; ++j)
                for (int field = 0; field < 2; ++field) {
                    unsigned id = (prob.x[j] >> (16 * field)) & 65535;
                    emit("p" + to_string(head(j)) + "_" + to_string(first(t, j) + field), halfwords.at(id));
                }
        }
    }
    if constexpr (Mode != Output)
        for (int i = 0; i < 2; ++i) {
            std::vector<string> terms;
            r[i].append_to(terms, Mode == PeakOnly ? '^' : '+');
            for (const auto &term : terms) {
                if (term == (Mode == PeakOnly ? Expr(-INFINITY).term : "#0"))
                    continue;
                Expr x(term);
                // Move the stripe's scale inside max by the monotonicity
                // lemma, then compare directly to upstream scaled leaves.
                if constexpr (Mode == PeakOnly) {
#include "replay_scale.inc"
                }
                emit((Mode == PeakOnly ? "peak" : "denom") + to_string(head(i)), x);
            }
        }
#undef float
}

void trace() {
    // One active row suffices for run(), whose only branch uses the
    // stripe count. The full range of active warps is checked separately.
    std::vector<float> part(heads * (256 * dim + 2));
    for (int count = 1; count <= 256; ++count) {
        stage = "stripes" + to_string(count);
        int n = count * stripe;
        Schedule{}.run(nullptr, nullptr, nullptr, nullptr, reinterpret_cast<unsigned short *>(part.data()),
                       Batch{n - 1, 1, n, false, false}, n, 0);
    }
    float2 stats[16];
    for (int h = 0; h < 16; ++h)
        stats[h] = {Expr("peak" + to_string(h)), Expr("denom" + to_string(h))};
    for (int end = 0; end <= 64; ++end) {
        stage = "replay" + to_string(end);
        for (int lane = 0; lane < 32; ++lane) {
            panel<PeakOnly, 64>(lane, 0, end, stats);
            panel<Denominator, 64>(lane, 0, end, stats);
            panel<Output, 32>(lane, 0, end, stats);
            panel<Output, 32>(lane, 32, end, stats);
        }
        stage = "far" + to_string(end);
        for (int lane = 0; lane < 32; ++lane)
            for (int key = 0; key < 64; key += 16)
                panel<Output, 16>(lane, key, end, stats);
    }
    stage = "full";
    for (int lane = 0; lane < 32; ++lane) {
        panel<PeakOnly, 64, true>(lane, 0, 64, stats);
        panel<Denominator, 64, true>(lane, 0, 64, stats);
        panel<Output, 32, true>(lane, 0, 64, stats);
        panel<Output, 32, true>(lane, 32, 64, stats);
    }
    stage = "far_full";
    for (int lane = 0; lane < 32; ++lane)
        for (int key = 0; key < 64; key += 16)
            panel<Output, 16, true>(lane, key, 64, stats);
}
} // namespace replay
