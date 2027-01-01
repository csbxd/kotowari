// Replay the production per-warp dot with symbolic word addresses. The
// separate codec proof supplies the content of each eight-word pack.
namespace narrow {
struct uint4 {
    int base;
};
struct Matrix {
    const uint4 *data;
    int n, k;
};
template <bool Streaming> uint4 expand(const uint4 *data, int count, int block, int lane) {
    static_assert(Streaming, "review the packed mv load policy");
    if (block < 0 || block >= count || lane < 0 || lane >= 32)
        throw std::runtime_error("invalid packed matrix access");
    return data[block * 32 + lane];
}
int item(uint4 pack, int index) {
    if (index < 0 || index >= 8)
        throw std::runtime_error("invalid BF16 word");
    return pack.base + index;
}
struct Dot {
    int first = -1, second = -1, result = -1;
};
struct Product {
    int weight, input, previous;
};
std::vector<Product> arena;
std::vector<bool> visited;
int token, width;
constexpr int weight_base = 1000000;
Dot fmaf(int a, int b, Dot c) {
    if (c.second != -1)
        throw std::runtime_error("FMA outside dot");
    arena.push_back({a, b, c.first});
    return {int(arena.size()) - 1};
}
Dot operator+(Dot a, Dot b) {
    if (a.second != -1 || b.second != -1)
        throw std::runtime_error("unexpected partials");
    return {a.first, b.first};
}
Dot warpsum(Dot partial) {
    // Follow both FMA chains backwards. Also pin their order for the
    // streaming-load optimization, beyond multiset equivalence.
    for (int parity = 0; parity < 2; ++parity) {
        int i = parity ? partial.second : partial.first;
        for (int base = width - 256; base >= 0; base -= 256)
            for (int j = 6 + parity; j >= 0; j -= 2) {
                auto term = arena.at(i);
                int col = base + threadIdx.x % 32 * 8 + j;
                if (term.weight != weight_base + width + col || term.input != token * width + col ||
                    visited.at(term.input))
                    throw std::runtime_error("mv FMA operands or order changed");
                visited[term.input] = true;
                i = term.previous;
            }
        if (i != -1)
            throw std::runtime_error("unexpected mv FMA prefix");
    }
    return {-1, -1, token++};
}
#define float Dot
#define __launch_bounds__(...)
#include "mv.inc"
#undef __launch_bounds__
#undef float
template <int T> void check(int k) {
    width = k;
    blockDim.x = 128;
    std::vector<uint4> weights(3 * k / 8), input(T * k / 8);
    for (int i = 0; i < int(weights.size()); ++i)
        weights[i].base = weight_base + i * 8;
    for (int i = 0; i < int(input.size()); ++i)
        input[i].base = i * 8;
    Matrix w{weights.data(), 3, k};
    for (bool packed : {false, true}) {
        visited.assign(T * k, false);
        Dot out[3 * T];
        for (int lane = 0; lane < 32; ++lane) {
            blockIdx.x = 0;
            threadIdx.x = 32 + lane;
            arena.clear();
            token = 0;
            if (packed)
                mv<T, true>(w, input.data(), out);
            else
                mv<T, false>(w, input.data(), out);
            if (token != T)
                throw std::runtime_error("mv warp count");
        }
        for (bool seen : visited)
            if (!seen)
                throw std::runtime_error("missing mv input");
        for (int i = 0; i < 3 * T; ++i)
            if (out[i].result != (i % 3 == 1 ? i / 3 : -1))
                throw std::runtime_error("mv output stride");
    }
    if constexpr (T > 1)
        check<T - 1>(k);
}
} // namespace narrow
