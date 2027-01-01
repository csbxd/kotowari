// Interpret the production panel writer and the byte-address portion of
// load16. Each nonzero BF16 word uniquely identifies Q/K or V and its
// source coordinate. The separate register proof starts at these vectors.
namespace panel_map {
using B = unsigned short;
constexpr int dim = native_attn::dim, lanes = native_attn::lanes, ld = dim + 8;
constexpr int size = 128 * ld, origin = 384; // a nonzero, 128-byte aligned address
alignas(128) B sm[size];
B src[144 * dim], values[144 * dim];
bool written[size];
static_assert(sizeof(B) == 2 && dim == 128 && lanes == 8);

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
template <bool Packed> unsigned address(const B *m, int ld) {
#include "replay_address.inc"
    return s;
}

template <int Rows, int Keys, bool Values, bool Full, bool Packed> void exercise(int slot) {
    constexpr int pitch = Packed ? dim : ld, cta = 2 * Rows, height = Keys * (Values ? 2 : 1);
    constexpr int base = 16;
    auto *buffer = sm + slot * height * pitch;
    for (int live = Full ? Keys : 1; live <= Keys; ++live) {
        for (int th = 0; th < cta; ++th) {
            threadIdx.x = th;
            panel<Rows, Keys, Values, Full, Packed>(buffer, src, values, base, base + live);
        }
        // Each 16x16 fragment uses 32 addresses. For ldmatrix.trans the
        // same addresses feed a different arrangement of the registers.
        for (int r0 = 0; r0 < height; r0 += 16)
            for (int c0 = 0; c0 < dim; c0 += 16)
                for (int lane = 0; lane < 32; ++lane) {
                    threadIdx.x = lane;
                    unsigned ptr = address<Packed>(buffer + r0 * pitch + c0, pitch);
                    if (ptr < origin || ptr % 16 || ptr + 16 > origin + sizeof(sm))
                        throw std::runtime_error("invalid ldmatrix address");
                    unsigned at = (ptr - origin) / sizeof(B);
                    int row = r0 + lane % 16, col = c0 + lane / 16 * 8;
                    int pos = (base + row % Keys) * dim + col;
                    const B *matrix = row < Keys ? src : values;
                    for (int j = 0; j < lanes; ++j) {
                        B expected = row % Keys < live ? matrix[pos + j] : 0;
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
    for (int i = 0; i < 144 * dim; ++i) {
        src[i] = i + 1;
        values[i] = i + 32769;
    }
    // Query loads are predicated even for a complete history stripe.
    exercise<128, 128, false, false, false>(0);
    exercise<64, 64, false, false, true>(0);
    for (int slot : {0, 1}) {
        exercise<128, 64, false, false, false>(slot);
        exercise<128, 64, false, true, false>(slot);
        exercise<64, 32, true, false, true>(slot);
        exercise<64, 32, true, true, true>(slot);
    }
}
} // namespace panel_map
