// Exercise the real codec bodies on a little-endian CPU. Collectives receive
// independent answers computed from the input block before any lane runs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using std::max;
using std::min;
#define __host__
#define __launch_bounds__(...)
#define __global__
#define __device__
#define __forceinline__ inline
struct Dim {
    unsigned x;
} blockIdx, blockDim{128}, threadIdx;
struct alignas(8) uint2 {
    unsigned x, y;
};
struct alignas(16) uint4 {
    unsigned x, y, z, w;
};
static_assert(sizeof(uint2) == 8 && sizeof(uint4) == 16 && sizeof(unsigned short) == 2);
static_assert(sizeof(unsigned) == 4 && sizeof(float) == 4);
uint2 make_uint2(unsigned x, unsigned y) {
    return {x, y};
}
uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) {
    return {x, y, z, w};
}
int test_number;
void require(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "codec CPU case %d failed at CTA %u thread %u\n", test_number, blockIdx.x,
                     threadIdx.x);
        std::exit(1);
    }
}
unsigned __byte_perm(unsigned x, unsigned y, unsigned selector) {
    unsigned result = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned k = (selector >> (4 * i)) & 7;
        result |= (((k < 4 ? x : y) >> (8 * (k % 4))) & 255) << (8 * i);
    }
    return result;
}
int __popc(unsigned x) {
    return __builtin_popcount(x);
}
int atomicAdd(int *p, int x) {
    int old = *p;
    *p += x;
    return old;
}
float __uint_as_float(unsigned u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// Only expand<true> may issue these loads. Validate both typed addresses
// independently before returning the bytes of the modeled read-only buffer.
const unsigned char *body;
int reads;
template <typename T> T __ldcs(const T *p) {
    int width = reads % 2 ? 4 : 8;
    int offset = reads / 2 * 384 + (reads % 2 ? 256 : 0) + threadIdx.x % 32 * width;
    require(body && sizeof(T) == size_t(width) && p == static_cast<const void *>(body + offset));
    ++reads;
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

// One warp lane's complete ordered list of (weight, activation, previous
// partial). Test the value entering each shuffle tree. formal/fp checks the
// actual inter-lane reduction, so this local interpreter supplies zero peers.
constexpr int columns = 11;
float operands[columns * 16 * 8][3], partials[16];
int operations, shuffles;
float trace_fma(float a, float x, float sum) {
    require(operations < columns * 16 * 8);
    float tuple[] = {a, x, sum};
    if (body)
        require(!std::memcmp(operands[operations], tuple, sizeof(tuple)));
    else
        std::memcpy(operands[operations], tuple, sizeof(tuple));
    ++operations;
    return std::fma(a, x, sum);
}
float __shfl_xor_sync(unsigned mask, float x, int delta) {
    require(mask == ~0u && shuffles < 16 * 5 && delta == (16 >> (shuffles % 5)));
    if (delta == 16) {
        auto &v = partials[shuffles / 5];
        if (body)
            require(!std::memcmp(&v, &x, sizeof(x)));
        else
            v = x;
    }
    ++shuffles;
    return 0.f;
}

unsigned maximum, expected_local, expected_n, count, first_entry, masks[8];
int step;
unsigned __reduce_max_sync(unsigned mask, unsigned local) {
    require(mask == ~0u && local == expected_local);
    return maximum;
}
unsigned __reduce_add_sync(unsigned mask, unsigned n) {
    require(mask == ~0u && n == expected_n);
    return count;
}
unsigned __reduce_or_sync(unsigned mask, unsigned v) {
    require(mask == ~0u && count == 1 && v == (expected_n ? first_entry : 0));
    return first_entry;
}
int __shfl_sync(unsigned mask, int value, int source) {
    static int broadcast;
    require(mask == ~0u && source == 0);
    if (!(threadIdx.x % 32))
        broadcast = value;
    return broadcast;
}
unsigned __ballot_sync(unsigned mask, bool flag) {
    require(mask == ~0u && step < 8);
    unsigned m = masks[step++];
    require(flag == bool((m >> (threadIdx.x % 32)) & 1));
    return m;
}

#define fmaf trace_fma
#include "../../cuda/codec.cuh"
#undef fmaf

constexpr int groups = 517; // includes a partial final CTA and room for a full spill table
constexpr int spill_start = (386 * groups + 15) / 16 * 16;
alignas(16) unsigned short raw[groups * 256];
alignas(16) unsigned char packed[spill_start + 512 * 16];
uint4 decoded[groups * 32];

void run(int b, int cursor = 0) {
    ++test_number;
    const auto w = raw + b * 256;
    unsigned short original[256];
    std::memcpy(original, w, sizeof(original));
    maximum = 7;
    for (int p = 0; p < 256; ++p)
        maximum = max(maximum, (w[p] >> 8) & 127u);
    unsigned base = maximum - 7;
    unsigned short trailer[8]{};
    count = 0;
    for (int j = 0; j < 8; ++j) {
        masks[j] = 0;
        for (int i = 0; i < 32; ++i) {
            unsigned p = i * 8 + j, high = (w[p] >> 8) & 127;
            if (high >= base)
                continue;
            masks[j] |= 1u << i;
            if (++count <= 7)
                trailer[count] = (high << 8) | p;
        }
    }
    first_entry = trailer[1];
    trailer[0] = count;
    bool valid = base <= 63 && count <= 7;
    bool single = count == 1 && (first_entry >> 8) + 8 >= base;
    bool spill = valid && count && !single;
    auto header = packed + groups * 384 + b * 2;
    auto record = packed + spill_start + cursor * 16;
    std::memset(packed + b * 384, 0xa5, 384);
    std::memset(header, 0xa5, 2);
    if (cursor < 512)
        std::memset(record, 0xa5, 16);
    blockIdx.x = b / 4;
    int err[2] = {0, cursor};
    for (int i = 0; i < 32; ++i) {
        threadIdx.x = (b % 4) * 32 + i;
        expected_local = 7;
        expected_n = 0;
        for (int j = 0; j < 8; ++j) {
            unsigned hi = (w[i * 8 + j] >> 8) & 127;
            expected_local = max(expected_local, hi);
            expected_n += hi < base;
        }
        step = 0;
        encode(raw, packed, groups, err);
        require(step == (spill && cursor < 512 ? 8 : 0));
    }
    require(!std::memcmp(original, w, sizeof(original)));
    require(err[0] == (!valid || (spill && cursor >= 512)));
    require(err[1] == cursor + int(spill));
    if (err[0])
        return; // Rank::load discards the attempted encoding and copies wbuf
    unsigned short tag = base;
    if (single)
        tag |= ((first_entry & 255) + 1) << 6;
    if (spill) {
        tag |= 0x8000 | (cursor << 6);
        require(!std::memcmp(trailer, record, 16));
    }
    require(!std::memcmp(&tag, header, 2));
    for (int i = 0; i < 32; ++i) {
        threadIdx.x = (b % 4) * 32 + i;
        unpack<true>(packed, groups, reinterpret_cast<uint4 *>(raw), err);
        unpack<false>(packed, groups, decoded, nullptr);
        uint4 v = decoded[b * 32 + i];
        require(!err[0] && !std::memcmp(&v, w + i * 8, 16));
        body = packed + b * 384;
        reads = 0;
        uint4 streamed = expand<true>(packed, groups, b, i);
        require(reads == 2 && !std::memcmp(&v, &streamed, 16));
        body = nullptr;
        require(err[1] == (b == 0 ? 0 : cursor + int(spill)));
        for (int j = 0; j < 8; ++j) {
            float f = item(v, j);
            unsigned bits;
            std::memcpy(&bits, &f, 4);
            require(bits == (unsigned(w[i * 8 + j]) << 16));
        }
    }
    if (test_number <= 128) {
        // Flip each of the 128 bits of a uint4, requiring one verification error.
        int bit = test_number - 1;
        threadIdx.x = (b % 4) * 32 + 31;
        auto &word = raw[b * 256 + 31 * 8 + bit / 16];
        word ^= 1u << (bit % 16);
        unpack<true>(packed, groups, reinterpret_cast<uint4 *>(raw), err);
        require(err[0] == 1);
        word ^= 1u << (bit % 16);
    }
}

template <int T> void compare_mv(const uint4 *x) {
    constexpr int n = groups / columns, k = columns * 256;
    static_assert(n * columns == groups);
    float y[T * n];
    for (int row : {0, n / 2, n - 1}) {
        blockIdx.x = row / 4;
        for (int lane = 0; lane < 32; ++lane) {
            threadIdx.x = (row % 4) * 32 + lane;
            reads = operations = shuffles = 0;
            mv<T, false>({reinterpret_cast<unsigned char *>(raw), n, k, false}, x, y);
            require(!reads && operations == columns * T * 8 && shuffles == 5 * T);
            body = packed + row * columns * 384;
            operations = shuffles = 0;
            mv<T, true>({packed, n, k, true}, x, y);
            require(reads == 2 * columns && operations == columns * T * 8 && shuffles == 5 * T);
            body = nullptr;
        }
    }
    if constexpr (T > 1)
        compare_mv<T - 1>(x);
}

void narrow() {
    // Build one full matrix mixing ordinary, inline and spilled blocks.
    for (int b = 0; b < groups; ++b) {
        auto w = raw + b * 256;
        for (int p = 0; p < 256; ++p)
            w[p] = (0x3b00 + ((73 * p + 19 * b) & 1023)) | ((p & 1) << 15);
        w[255] = 0x3e01;
        if (b % 3)
            w[0] = 0xb601;
        if (b % 3 == 2)
            w[1] = 0;
        run(b, b / 3);
    }
    alignas(16) unsigned short x[16 * columns * 256];
    for (unsigned i = 0; i < 16 * columns * 256; ++i)
        x[i] = (0x3900u + ((i * 1177 + i / 256) & 2047)) | ((i & 2) << 14);
    compare_mv<16>(reinterpret_cast<const uint4 *>(x));
    std::puts(
        "PASS host streaming: typed load addresses, ordered FMA inputs and warp partials, widths 1..16");
}

int main() {
    require(Matrix{packed, groups, 256, true}.bytes() == sizeof(packed));
    require(Matrix{packed, groups, 256, false}.bytes() == sizeof(raw));
    blockIdx.x = groups / 4;
    for (threadIdx.x = (groups % 4) * 32; threadIdx.x < blockDim.x; ++threadIdx.x) {
        encode(nullptr, nullptr, groups, nullptr);
        unpack<false>(nullptr, groups, nullptr, nullptr);
        unpack<true>(nullptr, groups, nullptr, nullptr);
    }
    // Each position visits every BF16 pattern exactly once. Group highs 0..70
    // are admissible, while 71..127 must reject the group and preserve wbuf.
    for (unsigned u = 0; u < 65536; ++u) {
        int b = u % groups;
        for (unsigned p = 0; p < 256; ++p) {
            unsigned hi = (u >> 8) & 127;
            if (hi < 64)
                hi = (hi & ~7u) + ((hi + p) % 8);
            else if (hi <= 70)
                hi = 64 + ((hi - 64 + p) % 7);
            raw[b * 256 + p] = ((u ^ (p << 15)) & 0x8000) | (hi << 8) | ((u + p) & 255);
        }
        run(b);
    }
    for (int n : {0, 1, 2, 3, 4, 5, 6, 7, 8, 32, 128, 255})
        for (int start = 0; start < 256; ++start) {
            int b = start;
            for (int p = 0; p < 256; ++p) {
                bool exception = ((33 * p + start) & 255) < n;
                int hi = exception ? (p + start) % 63 : 70;
                raw[b * 256 + p] = ((p & 1) << 15) | (hi << 8) | p;
            }
            run(b, (n * 7 + start * 3) % 512);
        }
    // The all-zero escape record at position 0 is valid. Distance 8 fits
    // even when the spill table is full. Distance 9 requires a free record.
    for (int gap = 1; gap <= 9; ++gap)
        for (int p = 0; p < 256; ++p) {
            std::fill_n(raw, 256, (gap + 7) << 8);
            raw[p] = (p & 1) << 15;
            run(0, 512);
            if (gap == 9)
                run(0, 511);
        }
    narrow();
    std::puts("PASS host codec: 65536 patterns per position and 5632 exception cases");
}
