// The host replays the launch choice, CTA shapes and P/Q/K/V store
// permutations. The common ldmatrix address helper is in panel.hpp.
namespace long_layout {
using panel_map::B;
using panel_map::dim;
using panel_map::lanes;
using panel_map::load16;
using panel_map::origin;
using panel_map::size;
using panel_map::sm;
#include "long_shape.inc"

using cudaStream_t = int;
struct Batch {
    int rows;
    bool narrow;
};
int selected;
template <int Rows> void run_long(const B *, const B *, const B *, B *, B *, Batch, int, int) {
    if (selected)
        throw std::runtime_error("duplicate long dispatch");
    selected = Rows;
}
#include "long_schedule.inc"

// Each label marks one 16-byte vector. The Q and K planes share an
// allocation. Subtract the K plane's aligned base when checking it alone.
template <int Height, int Width, int Pitch, int CTA, bool Packed, class Store>
void panel(int row0, Store dst) {
    static_assert(Height * Pitch <= size && Height * Width % (CTA * lanes) == 0);
    static_assert(Height % 16 == 0 && Width % 16 == 0 && Pitch % 8 == 0);
    if ((row0 * Pitch) % 64)
        throw std::runtime_error("unaligned long panel base");
    int label[Height * Pitch / lanes] = {};
    for (int t = 0; t < CTA; ++t)
        for (int i = 0; i < Height * Width / (CTA * lanes); ++i) {
            int pack = t + i * CTA, r = pack / (Width / lanes), c = (pack % (Width / lanes)) * lanes;
            int where = dst(row0 + r, c);
            if (where < 0 || where + lanes > Width || where % lanes)
                throw std::runtime_error("invalid long panel vector");
            int &word = label[(r * Pitch + where) / lanes];
            if (word)
                throw std::runtime_error("overlapping long panel stores");
            word = pack + 1;
        }
    for (int row = 0; row < Height; row += 16)
        for (int col = 0; col < Width; col += 16)
            for (int lane = 0; lane < 32; ++lane) {
                threadIdx.x = lane;
                // Both PTX orientations consume the same byte addresses.
                unsigned ptr = load16<false, Packed>(sm + row * Pitch + col, Pitch).ptr;
                unsigned offset = ptr - origin;
                if (offset % 16 || offset >= 2 * Height * Pitch)
                    throw std::runtime_error("invalid long panel load");
                int expected = ((row + lane % 16) * Width + col) / lanes + lane / 16;
                if (label[offset / 16] != expected + 1)
                    throw std::runtime_error("long panel coordinate mismatch");
                label[offset / 16] = 0;
            }
    for (int tag : label)
        if (tag)
            throw std::runtime_error("unconsumed long vector");
}

template <int Rows> void score() {
#include "long_score_shape.inc"
    if (cta != (Rows == 16 ? 128 : 256) || key_tile != (Rows == 128 ? 128 : 64) || step != 64 ||
        packed != (Rows != 128) || ld != (packed ? step : step + 8) || width != key_tile + 8 ||
        wy != (Rows == 16    ? 1
               : Rows == 128 ? 4
                             : 2) ||
        wx * wy * 32 != cta)
        throw std::runtime_error("unexpected long score shape");
    panel<Rows, step, ld, cta, packed>(0, qk);
    panel<key_tile, step, ld, cta, packed>(Rows, qk);
    int next = 0;
#include "long_channels.inc"
    {
        if (off + d != next)
            throw std::runtime_error("long QK contraction order changed");
        next += 16;
    }
    if (next != dim)
        throw std::runtime_error("incomplete long QK contraction");
}
template <int Tile> void value() {
#include "long_value_shape.inc"
    if (Rows != (Tile == 128 ? 64 : Tile) || Step != (Tile == 128 ? 32 : 64) || packed != (Tile != 128) ||
        py != (packed ? Step : Step + 8) || vy != (packed ? dim : dim + 8) || my != (Rows <= 32 ? 1 : 2) ||
        wc != 4 || mx != 2 || items * cta * lanes != Rows * Step)
        throw std::runtime_error("unexpected long PV shape");
    panel<Rows, Step, py, cta, packed>(0, p);
    panel<Step, dim, vy, cta, packed>(0, v);
}

void check() {
    for (int n = 1; n <= 256; ++n)
        for (bool narrow : {false, true}) {
            if (narrow && n > 16)
                continue;
            selected = 0;
            long_attention(nullptr, nullptr, nullptr, nullptr, nullptr, Batch{n, narrow}, 0, 0);
            if (selected != (!narrow ? 128 : n == 1 ? 16 : n == 2 ? 32 : 64))
                throw std::runtime_error("incorrect long dispatch");
        }
    score<16>();
    score<32>();
    score<64>();
    score<128>();
    value<16>();
    value<32>();
    value<64>();
    value<128>();
}
} // namespace long_layout
