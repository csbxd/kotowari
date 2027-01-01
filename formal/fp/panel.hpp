// Interpret the production panel writer and the byte-address portion of
// load16. Each nonzero BF16 word uniquely identifies Q/K or V and its
// source coordinate. The separate register proof starts at these vectors.
namespace panel_map {
using B = unsigned short;
constexpr int dim = native_attn::dim, lanes = native_attn::lanes, heads = native_attn::heads;
constexpr int size = 128 * dim, origin = 384; // a nonzero, 128-byte aligned address
constexpr int first = 16, source_size = (first + 3 * 64) * dim;
alignas(128) B sm[size];
B src[source_size], values[source_size];
bool written[size];
static_assert(sizeof(sm) == 32 * 1024 && dim == 128 && lanes == 8 && source_size < 32768);

void __pipeline_commit() {}
void __pipeline_memcpy_async(B *to, const B *from, int bytes, int pad) {
    auto at = to - sm;
    if (at < 0 || at + lanes > size || at % lanes || bytes != 16 || (pad && pad != 16))
        throw std::runtime_error("invalid shared-memory panel vector");
    for (int j = 0; j < lanes; ++j) {
        if (written[at + j])
            throw std::runtime_error("duplicated panel store");
        written[at + j] = true;
        to[j] = pad ? 0 : from[j];
    }
}
#include "replay_panel.inc"

unsigned __cvta_generic_to_shared(const B *p) {
    return origin + (p - sm) * sizeof(B);
}
struct Matrix16 {
    unsigned ptr;
    bool transposed;
};
template <bool Transpose, bool Packed = false> Matrix16 load16(const B *m, int ld) {
#include "replay_address.inc"
    return {s, Transpose};
}

// Execute each actual load expression, including the packed and transpose flags.
template <int Step, bool Query> Matrix16 read(const B *buf, int r0, int c0) {
    int d = c0 / 16, j = d;
    if constexpr (Query) {
        int warp = r0 / heads;
        Matrix16 query[dim / 16];
#include "replay_q_load.inc"
        return query[d];
    } else if (r0 < Step) {
        int t = r0 / 16;
#include "replay_k_load.inc"
        return b;
    } else {
        int t = (r0 - Step) / 16;
#include "replay_v_load.inc"
        return b;
    }
}

// The first KV panel is loaded directly. Turns 1 and 2 exercise prefetch
// from slot 0 to 1 and back. Each valid source word has its own label.
template <int Rows, int Step, bool output, bool Full> void exercise(int turn) {
    constexpr bool query = Rows == Step;
    constexpr int cta = 2 * Rows, rows_per_buffer = Step * (output ? 2 : 1);
    constexpr int row_base = first, key0 = first;
    const B *q = src, *k = src, *v = values;
    int base = first + turn * Step;
    for (int live = Full ? Step : 1; live <= Step; ++live) {
        int n = base + live, m = n;
        for (int th = 0; th < cta; ++th) {
            threadIdx.x = th;
            if constexpr (query) {
#include "replay_q_stage.inc"
            } else if (!turn) {
#include "replay_kv_stage.inc"
            } else {
                int key = base - Step;
#include "replay_cur.inc"
#include "replay_prefetch.inc"
            }
        }
        int key = base;
#include "replay_cur.inc"
#include "replay_buffer.inc"
        if (buf != sm + (turn % 2) * rows_per_buffer * dim)
            throw std::runtime_error("incorrect prefill buffer selection");
        // Each 16x16 fragment uses 32 addresses. For ldmatrix.trans the
        // same addresses feed a different arrangement of the registers.
        for (int r0 = 0; r0 < rows_per_buffer; r0 += 16)
            for (int c0 = 0; c0 < dim; c0 += 16)
                for (int lane = 0; lane < 32; ++lane) {
                    threadIdx.x = lane;
                    auto [ptr, transposed] = read<Step, query>(buf, r0, c0);
                    if (transposed != (r0 >= Step))
                        throw std::runtime_error("invalid K/V transpose");
                    if (ptr < origin || ptr % 16 || ptr + 16 > origin + sizeof(sm))
                        throw std::runtime_error("invalid ldmatrix address");
                    unsigned at = (ptr - origin) / sizeof(B);
                    int row = r0 + lane % 16, col = c0 + lane / 16 * 8;
                    int pos = (base + row % Step) * dim + col;
                    const B *matrix = row < Step ? src : values;
                    for (int j = 0; j < lanes; ++j) {
                        B expected = row % Step < live ? matrix[pos + j] : 0;
                        if (!written[at + j] || sm[at + j] != expected)
                            throw std::runtime_error("panel store/load coordinate mismatch");
                        written[at + j] = false;
                    }
                }
        for (bool pending : written)
            if (pending)
                throw std::runtime_error("unconsumed shared-memory word");
    }
}

void check() {
    for (int i = 0; i < source_size; ++i) {
        src[i] = i + 1;
        values[i] = i + 32769;
    }
    // Query loads are predicated even for a complete history stripe.
    exercise<128, 128, false, false>(0);
    exercise<64, 64, false, false>(0);
    for (int turn : {0, 1, 2}) {
        exercise<128, 64, false, false>(turn);
        exercise<128, 64, false, true>(turn);
        exercise<64, 32, true, false>(turn);
        exercise<64, 32, true, true>(turn);
        exercise<128, 16, true, false>(turn);
        exercise<128, 16, true, true>(turn);
    }
}
} // namespace panel_map
