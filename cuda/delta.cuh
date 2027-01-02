// The active model starts as Coder393. Only the host holds the reversible delta.
// GPU scratch belongs to Rank and is borrowed exclusively at request boundaries.
#include <openssl/sha.h>
namespace delta {
constexpr unsigned layers = 52, groups = 4, ranks = 2, block = 256;
constexpr size_t record_limit = 78u << 20;
struct Record {
    const unsigned *words;
    int bytes;
};
struct Patch {
    vector<unsigned> storage;
    Record records[layers][ranks][groups]{};
    bool official = false;
    bool enabled() const { return !storage.empty(); }

    void load() {
        auto path = getenv("KOTOWARI_DELTA_FILE");
        auto pin = getenv("KOTOWARI_DELTA_SHA256");
        if (!path && !pin)
            return;
        REQ(path && *path && pin && strlen(pin) == 64);
        ifstream f(path, ios::binary | ios::ate);
        auto length = f.tellg();
        REQ(f && length > 32 && length <= (8LL << 30) && length % 4 == 0);
        storage.resize(size_t(length) / 4);
        f.seekg(0);
        auto bytes = reinterpret_cast<unsigned char *>(storage.data());
        REQ(f.read((char *)bytes, length));
        unsigned char digest[SHA256_DIGEST_LENGTH];
        REQ(SHA256(bytes, size_t(length), digest));
        char hex[65];
        for (unsigned i = 0; i < sizeof(digest); ++i)
            snprintf(hex + i * 2, 3, "%02x", digest[i]);
        REQ(strcasecmp(pin, hex) == 0);

        const unsigned header[] = {layers, ranks, groups, block, H, 0};
        REQ(!memcmp(bytes, "KOTODLT1", 8) && !memcmp(storage.data() + 2, header, sizeof(header)));
        size_t pos = 8;
        unsigned id = 0;
        for (int l = 0; l < layers; ++l)
            for (auto &r : g) {
                auto &z = r.L[l];
                int j = 0;
                for (auto m : {z.qg, z.o, z.up, z.down}) {
                    REQ(pos + 4 <= storage.size());
                    const auto *p = storage.data() + pos;
                    const unsigned blocks = m.n * m.k / block;
                    REQ(p[0] == id && p[1] == blocks && p[3] <= blocks * block);
                    const size_t n = 4 + blocks + (size_t(p[2]) + 3) / 4 + 2;
                    REQ(n * 4 <= record_limit && pos + n <= storage.size() && !p[4]);
                    REQ(!p[n - 1] && !p[n - 2]);
                    for (unsigned b = 0; b < blocks; ++b) {
                        const unsigned end = b + 1 < blocks ? p[5 + b] : p[2];
                        REQ(p[4 + b] < end && end <= p[2]);
                    }
                    records[l][r.id][j++] = {p, int(4 * n)};
                    pos += n;
                    ++id;
                }
            }
        REQ(pos == storage.size());
        fprintf(stderr, "delta bytes=%zu records=%u sha256=%s\n", pos * 4, id, hex);
    }
};
static Patch patch;

__device__ __forceinline__ unsigned peek(const unsigned *bits, unsigned pos) {
    const auto i = pos >> 5;
    return __funnelshift_r(bits[i], bits[i + 1], pos & 31);
}
// Low bits first, Rice(2) zero runs followed by a signed gamma magnitude.
// There are two zero guard words beyond each payload for the funnel shift.
__global__ void apply(unsigned short *w, const unsigned *record, int blocks, int sign, int *bad) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks)
        return;
    const auto *offset = record + 4;
    const auto *bits = offset + blocks;
    unsigned pos = offset[b] * 8, end = (b + 1 == blocks ? record[2] : offset[b + 1]) * 8;
    unsigned j = 0;
    while (pos < end) {
        unsigned a = peek(bits, pos);
        if (!a) {
            pos += 32;
            j += 128;
            if (j > block)
                break;
            continue;
        }
        int zeros = __ffs(a) - 1;
        pos += zeros + 1;
        if (pos + 2 > end)
            break;
        a = peek(bits, pos);
        pos += 2;
        j += zeros * 4 + (a & 3);
        if (j == block && end - pos < 8 && !(peek(bits, pos) & ((1u << (end - pos)) - 1)))
            return;
        if (j >= block)
            break;
        int width = __ffs(a >> 2) - 1;
        if (width < 0 || width > 15 || pos + 2 * width + 2 > end)
            break;
        pos += width + 1;
        a = peek(bits, pos);
        pos += width + 1;
        int mag = (1 << width) + (a & ((1u << width) - 1));
        bool negative = (a >> width) & 1;
        if (mag > 32768 || (mag == 32768 && !negative))
            break;
        // Unsigned 16-bit conversion is modulo 65536, including signed zero.
        w[b * block + j] += sign * (negative ? -mag : mag);
        ++j;
    }
    atomicAdd(bad, 1);
}

inline void fence(Rank &r) {
    r.use();
    r.sync();
    CHECK(cudaStreamSynchronize(r.link));
}

inline void convert(Rank &r, int sign) {
    r.use();
    // Half the existing pinned prompt buffer per rank. A large record can
    // take multiple transfers. The full record resides in p (>=312 MiB).
    const size_t cap_bytes = size_t(chunk) * H;
    auto *host = reinterpret_cast<unsigned char *>(input) + r.id * cap_bytes;
    auto *device = reinterpret_cast<unsigned char *>(r.p);
    auto *raw_words = reinterpret_cast<unsigned short *>(r.wbuf);
    REQ(chunk >= 4096);
    for (int l = 0; l < layers; ++l) {
        auto &z = r.L[l];
        int j = 0;
        for (Matrix m : {z.qg, z.o, z.up, z.down}) {
            const Record &rec = patch.records[l][r.id][j++];
            int blocks = m.n * m.k / block, grid = (blocks + 3) / 4;
            if (m.packed)
                unpack<false><<<grid, 128, 0, r.s>>>(m.data, blocks, (uint4 *)r.wbuf, nullptr);
            else
                r.d2d(r.wbuf, m.data, m.bytes());
            for (size_t off = 0; off < size_t(rec.bytes); off += cap_bytes) {
                auto n = min(cap_bytes, size_t(rec.bytes) - off);
                memcpy(host, (const unsigned char *)rec.words + off, n);
                CHECK(cudaMemcpyAsync(device + off, host, n, cudaMemcpyHostToDevice, r.link));
                CHECK(cudaStreamSynchronize(r.link));
            }
            apply<<<(blocks + 127) / 128, 128, 0, r.s>>>(raw_words, (const unsigned *)r.p, blocks, sign,
                                                         r.bad);
            if (m.packed) {
                encode<<<grid, 128, 0, r.s>>>(raw_words, m.data, blocks, r.bad);
                // A failed encode may not be decoded. Never grow the matrix
                // buffer or continue serving a partly converted checkpoint.
                REQ(r.errors() == 0);
                unpack<true><<<grid, 128, 0, r.s>>>(m.data, blocks, (uint4 *)r.wbuf, r.bad);
            } else
                r.d2d(m.data, r.wbuf, m.bytes());
            REQ(r.errors() == 0);
        }
    }
    CHECK(cudaGetLastError());
}

inline void select_model(bool official) {
    if (official == patch.official)
        return;
    REQ(patch.enabled());
    for (auto &r : g)
        fence(r);
    const int sign = official ? 1 : -1;
    thread other([sign] { convert(g[1], sign); });
    convert(g[0], sign);
    other.join();
    // An error above terminates the worker. Both ranks must commit together.
    patch.official = official;
}
} // namespace delta
