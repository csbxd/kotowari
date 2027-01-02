// Coder393 <-> official Muse Glimmer. Treat each BF16 as a 16-bit word, never as a float.
// Build and verify are deliberately separate passes. The latter uses the persisted payload.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#include <unistd.h>

namespace {
using namespace std;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using Words = vector<u16>;
using Clock = chrono::steady_clock;
constexpr u32 layers = 52, hidden = 6656, ff = 19968, vocab = 202048;
constexpr u32 block = 256, max_record = 78 << 20;
constexpr array<u32, 6> header{layers, 2, 4, block, hidden, 0};
constexpr array<u32, 4> sizes{4352 * hidden, hidden * 2048, ff * hidden, hidden * (ff / 2)};
constexpr u32 gate = 2048 * hidden;
constexpr u32 n_index = 2 + layers * 12 + 1;
constexpr char magic[] = "KOTODLT1";

void require(bool ok, const string &msg) {
    if (!ok)
        throw runtime_error(msg);
}

double elapsed(Clock::time_point start) {
    return chrono::duration<double>(Clock::now() - start).count();
}

// Each group stores byte offsets into a concatenation of byte-aligned blocks.
// Within a block bits are little-endian, with no padding between codes.
struct Writer {
    vector<u8> &out;
    u64 bits = 0;
    unsigned used = 0;

    void put(u32 value, unsigned n) {
        bits |= u64(value) << used;
        used += n;
        while (used >= 8) {
            out.push_back(u8(bits));
            bits >>= 8;
            used -= 8;
        }
    }

    // Golomb-Rice k=2. Gap 256 has 64 leading zeros; avoid shifts by 64.
    void gap(unsigned n) {
        unsigned zeros = n >> 2;
        while (zeros >= 8) {
            put(0, 8);
            zeros -= 8;
        }
        put((1U | ((n & 3U) << 1)) << zeros, zeros + 3);
    }

    // Signed gamma. Use the canonical interval [-32768,32767] mod 2^16.
    void delta(u16 word) {
        u32 neg = word >= 32768;
        u32 magnitude = neg ? 65536U - word : word;
        unsigned k = 31 - __builtin_clz(magnitude);
        u32 tail = magnitude - (1U << k);
        put((1U | (tail << 1) | (neg << (k + 1))) << k, 2 * k + 2);
    }
};

u32 encode_block(vector<u8> &out, const u16 *coder, const u16 *official) {
    Writer w{out};
    u32 start = 0, changed = 0;
    for (u32 j = 0; j < block; ++j) {
        u16 diff = u16(official[j] - coder[j]);
        if (diff) {
            w.gap(j - start);
            w.delta(diff);
            start = j + 1;
            ++changed;
        }
    }
    w.gap(block - start);
    if (w.used)
        out.push_back(u8(w.bits));
    return changed;
}

// Bound every read to its own block. Padding must end at the next byte.
struct Reader {
    const u8 *p;
    u32 end, pos = 0;

    bool unary(u32 limit, u32 &n) {
        n = 0;
        while (pos < end) {
            unsigned bit = (p[pos / 8] >> (pos % 8)) & 1U;
            ++pos;
            if (bit)
                return true;
            if (++n > limit)
                return false;
        }
        return false;
    }
    // At most 16 bits after any unary code.
    bool get(u32 n, u32 &value) {
        if (pos + n > end)
            return false;
        value = 0;
        for (u32 i = 0; i < n; ++i, ++pos)
            value |= ((p[pos / 8] >> (pos % 8)) & 1U) << i;
        return true;
    }
};

// Rebuild both targets from independent sources, including unchanged words.
int check_block(const u8 *p, u32 len, const u16 *coder, const u16 *official) {
    // Max code is 35 bits per changed word, plus a 3-bit terminal gap.
    if (!len || len > (block * 35 + 3 + 7) / 8)
        return -1;
    Reader r{p, 8 * len};
    u16 forward[block], reverse[block];
    memcpy(forward, coder, sizeof(forward));
    memcpy(reverse, official, sizeof(reverse));
    int changed = 0;
    u32 j = 0, q, rem;
    for (;;) {
        if (!r.unary(64, q) || !r.get(2, rem))
            return -1;
        j += 4 * q + rem;
        if (j >= block)
            break;
        if (!r.unary(15, q) || !r.get(q + 1, rem))
            return -1;
        u32 neg = rem >> q;
        u32 mag = (1U << q) + (rem & ((1U << q) - 1));
        if (mag > 32767 + neg)
            return -1;
        int d = neg ? -int(mag) : int(mag);
        forward[j] = u16(coder[j] + d);
        reverse[j] = u16(official[j] - d);
        ++changed;
        ++j;
    }
    if (j != block || r.end - r.pos >= 8 || !r.get(r.end - r.pos, rem) || rem != 0)
        return -1;
    if (memcmp(forward, official, sizeof(forward)) || memcmp(reverse, coder, sizeof(reverse)))
        return -1;
    return changed;
}

struct Source {
    string path;
    u64 offset;
    u32 n, k;

    ifstream open() const {
        ifstream f(path, ios::binary);
        f.seekg(offset);
        require(bool(f), "cannot open or seek " + path);
        return f;
    }
};

using Index = array<Source, n_index>;

Index read_index(const string &path) {
    Index entries;
    ifstream input(path);
    size_t next = 0;
    auto expect = [&](u32 n, u32 k) {
        auto &v = entries.at(next++);
        require(bool(input >> v.path >> v.offset >> v.n >> v.k) && v.n == n && v.k == k &&
                    v.offset % 2 == 0 && v.offset <= (1ULL << 40),
                "invalid model.idx entry " + to_string(next) + " in " + path);
    };
    expect(vocab, hidden);
    expect(1, hidden);
    for (u32 i = 0; i < layers; ++i) {
        for (int j = 0; j < 4; ++j)
            expect(1, hidden);
        for (u32 rows : {4096, 256, 256, 4096})
            expect(rows, hidden);
        expect(hidden, 4096);
        expect(ff, hidden);
        expect(ff, hidden);
        expect(hidden, ff);
    }
    expect(vocab, hidden);
    input >> ws;
    require(next == entries.size() && input.eof(), "unexpected data in " + path);
    return entries;
}

void read_exact(istream &in, void *ptr, size_t bytes) {
    if (!in.read(static_cast<char *>(ptr), bytes))
        throw runtime_error("short read");
}

void write_exact(FILE *out, const void *ptr, size_t bytes) {
    if (fwrite(ptr, 1, bytes, out) != bytes)
        throw runtime_error("short write");
}

struct Pair {
    Words coder, official;
};

struct Stats {
    u64 shared = 0, words = 0, changed = 0, bytes = 32, payload = 0, index_bytes = 0;
    u32 records = 0, largest = 0;

    void add(u32 blocks, u32 size, u32 count, u32 nbytes) {
        ++records;
        words += u64(blocks) * block;
        changed += count;
        bytes += nbytes;
        largest = max(largest, nbytes);
        payload += size;
        index_bytes += blocks * 4;
    }
};

void shared(const Index &a, const Index &b, u32 id, Stats &stats) {
    auto left = a[id].open(), right = b[id].open();
    size_t n = size_t(a[id].n) * a[id].k;
    size_t chunk = min(n, size_t(1 << 21));
    Words x(chunk), y(chunk);
    stats.shared += n;
    for (size_t i = 0; i < n; i += chunk) {
        size_t bytes = min(chunk, n - i) * 2;
        read_exact(left, x.data(), bytes);
        read_exact(right, y.data(), bytes);
        require(!memcmp(x.data(), y.data(), bytes),
                "different fixed tensor model.idx[" + to_string(id) + "]");
    }
}

// Follow Rank::load. Q/K/V/gate and gate/up are split separately, then
// concatenated. O/down are split through the middle of each individual row.
void split(istream &f, const Source &v, u16 *left, u16 *right, bool columns, Words &buffer) {
    if (!columns) {
        size_t bytes = size_t(v.n) * v.k;
        read_exact(f, left, bytes);
        read_exact(f, right, bytes);
        return;
    }
    u32 half = v.k / 2;
    u32 step = max(1U, (1U << 21) / v.k);
    buffer.resize(size_t(step) * v.k);
    for (u32 row = 0; row < v.n; row += step) {
        u32 rows = min(v.n - row, step);
        read_exact(f, buffer.data(), size_t(rows) * v.k * 2);
        for (u32 j = 0; j < rows; ++j) {
            const u16 *source = buffer.data() + j * v.k;
            memcpy(left + (row + j) * half, source, half * 2);
            memcpy(right + (row + j) * half, source + half, half * 2);
        }
    }
}

using Layer = array<Pair, 8>;

void load_layer(const Index &a, const Index &b, u32 layer, Layer &w, Stats &stats) {
    u32 first = 2 + 12 * layer;
    for (u32 j = 0; j < 4; ++j)
        shared(a, b, first + j, stats);
    Words scratch;
    u32 src = first + 4;
    for (u32 m = 0; m < 4; ++m) {
        auto &x = w[m], &y = w[m + 4];
        for (auto p : {&x.coder, &x.official, &y.coder, &y.official})
            p->resize(sizes[m]);
        u32 parts[] = {4, 1, 2, 1};
        u32 offset = 0;
        for (u32 p = 0; p < parts[m]; ++p, ++src) {
            auto left = a[src].open(), right = b[src].open();
            split(left, a[src], x.coder.data() + offset, y.coder.data() + offset, m % 2, scratch);
            split(right, b[src], x.official.data() + offset, y.official.data() + offset, m % 2, scratch);
            offset += a[src].n * a[src].k / 2;
        }
        require(offset == sizes[m], "matrix split size");
        if (m == 0) {
            for (auto t : {&x, &y})
                require(
                    !memcmp(t->coder.data() + offset - gate, t->official.data() + offset - gate, gate * 2),
                    "attention gate differs in layer " + to_string(layer));
        }
    }
}

u32 record_size(u32 blocks, u32 size) {
    u64 total = 16 + u64(blocks) * 4 + ((u64(size) + 3) & ~3ULL) + 8;
    require(total <= max_record, "record exceeds 78 MiB workspace");
    return u32(total);
}

struct Segment {
    vector<u8> data;
    u32 changed = 0;
};

void build_record(FILE *out, u32 id, const Pair &w, Stats &stats) {
    const u32 blocks = w.coder.size() / block;
    const u32 stride = 4096;
    vector<Segment> parts((blocks + stride - 1) / stride);
    vector<u32> offsets(blocks);
#pragma omp parallel for schedule(dynamic)
    for (int p = 0; p < int(parts.size()); ++p) {
        auto &s = parts[p];
        u32 start = p * stride, end = min(start + stride, blocks);
        s.data.reserve(size_t(end - start) * 64);
        for (u32 i = start; i < end; ++i) {
            offsets[i] = s.data.size();
            s.changed += encode_block(s.data, &w.coder[i * block], &w.official[i * block]);
        }
    }
    u32 size = 0, changed = 0;
    for (u32 i = 0; i < parts.size(); ++i) {
        for (u32 j = i * stride; j < min((i + 1) * stride, blocks); ++j)
            offsets[j] += size;
        size += parts[i].data.size();
        changed += parts[i].changed;
    }
    u32 nbytes = record_size(blocks, size);
    array<u32, 4> meta{id, blocks, size, changed};
    write_exact(out, meta.data(), sizeof(meta));
    write_exact(out, offsets.data(), blocks * 4);
    for (const auto &part : parts)
        write_exact(out, part.data.data(), part.data.size());
    u8 tail[12] = {};
    write_exact(out, tail, nbytes - 16 - blocks * 4 - size);
    stats.add(blocks, size, changed, nbytes);
}

void verify_record(istream &in, u32 id, const Pair &w, Stats &stats) {
    array<u32, 4> meta;
    read_exact(in, meta.data(), sizeof(meta));
    auto [ordinal, blocks, size, changed] = meta;
    require(ordinal == id && blocks == w.coder.size() / block, "bad record " + to_string(id));
    u32 nbytes = record_size(blocks, size);
    vector<u32> offsets(blocks + 1);
    read_exact(in, offsets.data(), blocks * 4);
    offsets.back() = size;
    require(offsets.front() == 0, "bad first offset");
    vector<u8> data(nbytes - 16 - blocks * 4);
    read_exact(in, data.data(), data.size());
    require(all_of(data.begin() + size, data.end(), [](u8 v) { return !v; }), "bad record padding");
    u32 actual = 0;
    int bad = int(blocks);
#pragma omp parallel for reduction(+ : actual) reduction(min : bad)
    for (int i = 0; i < int(blocks); ++i) {
        u32 start = offsets[i], end = offsets[i + 1];
        int n = start < end && end <= size ? check_block(data.data() + start, end - start,
                                                         &w.coder[i * block], &w.official[i * block])
                                           : -1;
        if (n < 0)
            bad = min(bad, i);
        else
            actual += n;
    }
    require(bad == int(blocks),
            "bit check failed or malformed block " + to_string(bad) + " in record " + to_string(id));
    require(changed == actual, "wrong change count");
    stats.add(blocks, size, changed, nbytes);
}

void run(const string &mode, const Index &coder, const Index &official, FILE *out, ifstream &in, Stats &stats,
         Clock::time_point start) {
    shared(coder, official, 0, stats);
    shared(coder, official, 1, stats);
    shared(coder, official, n_index - 1, stats);
    array<u32, 6> meta{};
    char label[8];
    if (out) {
        write_exact(out, magic, 8);
        write_exact(out, header.data(), sizeof(header));
    } else {
        read_exact(in, label, sizeof(label));
        read_exact(in, meta.data(), sizeof(meta));
        require(!memcmp(label, magic, 8) && meta == header, "invalid KOTODLT1 header");
    }
    Layer matrices;
    for (u32 i = 0; i < layers; ++i) {
        load_layer(coder, official, i, matrices, stats);
        for (auto &m : matrices) {
            if (out)
                build_record(out, stats.records, m, stats);
            else
                verify_record(in, stats.records, m, stats);
        }
        cerr << mode << " layer=" << i + 1 << "/" << layers << " bytes=" << stats.bytes
             << " changed_words=" << stats.changed << " elapsed=" << elapsed(start) << endl;
    }
    if (!out)
        require(in.peek() == EOF && !in.bad(), "unexpected trailing data");
    require(stats.records == layers * 8 && stats.changed > 0, "missing weight changes");
}

void test() {
    // Golden bytes from an independent little-endian bit-string implementation.
    array<u16, block> a{}, b{};
    auto golden = [&](initializer_list<pair<u32, int>> changes, const string &hex) {
        b = a;
        for (auto [i, value] : changes)
            b[i] = u16(a[i] + value);
        vector<u8> bytes;
        u32 count = encode_block(bytes, a.data(), b.data());
        require(count == changes.size() && bytes.size() * 2 == hex.size(), "wrong block length");
        for (size_t i = 0; i < bytes.size(); ++i)
            require(bytes[i] == stoul(hex.substr(i * 2, 2), nullptr, 16), "wrong code");
        require(check_block(bytes.data(), bytes.size(), a.data(), b.data()) == int(count), "decode failed");
        require(check_block(bytes.data(), bytes.size() - 1, a.data(), b.data()) == -1, "truncation missed");
        bytes.push_back(0);
        require(check_block(bytes.data(), bytes.size(), a.data(), b.data()) == -1, "extra byte missed");
    };
    golden({}, "000000000000000001");
    golden({{0, 1}}, "090000000000000070");
    golden({{255, -1}}, "00000000000000801f");
    golden({{0, -32768}}, "0100040004000000000000001c");
    golden({{255, 32767}}, "00000000000000800300ff7f01");
    golden({{0, 1}, {1, -1}, {255, -32768}}, "2903000000000000000600080018");
    // Exercise every possible delta, including signed zero and NaN patterns.
    for (u32 base = 0; base < 65536; base += block) {
        for (u32 i = 0; i < block; ++i) {
            a[i] = u16(65535 - i * 17);
            b[i] = u16(a[i] + base + i);
        }
        vector<u8> bytes;
        u32 n = encode_block(bytes, a.data(), b.data());
        require(check_block(bytes.data(), bytes.size(), a.data(), b.data()) == int(n), "word mismatch");
        b[127] ^= 1;
        require(check_block(bytes.data(), bytes.size(), a.data(), b.data()) == -1, "wrong target accepted");
    }
    const Words full{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    {
        istringstream f(string(reinterpret_cast<const char *>(full.data()), full.size() * 2));
        Words x(6), y(6), scratch;
        split(f, Source{"", 0, 4, 3}, x.data(), y.data(), false, scratch);
        require(x == Words{0, 1, 2, 3, 4, 5} && y == Words{6, 7, 8, 9, 10, 11}, "row split failure");
        f.seekg(0);
        split(f, Source{"", 0, 2, 6}, x.data(), y.data(), true, scratch);
        require(x == Words{0, 1, 2, 6, 7, 8} && y == Words{3, 4, 5, 9, 10, 11}, "column split failure");
    }

    // Span two parallel encoding segments. Check framing, padding and damage.
    Pair pair;
    pair.coder.resize(4113 * block, 1234);
    pair.official = pair.coder;
    for (size_t i = 0; i < pair.coder.size(); i += 11)
        pair.official[i] = u16(i);
    unique_ptr<FILE, int (*)(FILE *)> f(tmpfile(), fclose);
    require(bool(f), "cannot open test file");
    Stats written, parsed;
    build_record(f.get(), 7, pair, written);
    rewind(f.get());
    string data(written.largest, 0);
    require(fread(data.data(), 1, data.size(), f.get()) == data.size(), "record read failure");
    istringstream src(data);
    verify_record(src, 7, pair, parsed);
    require(written.bytes == parsed.bytes && written.changed == parsed.changed, "record mismatch");
    for (size_t pos : {size_t(0), size_t(16), size_t(16 + 4113 * 4), data.size() - 1}) {
        data[pos] ^= 1;
        istringstream bad(data);
        bool rejected = false;
        try {
            verify_record(bad, 7, pair, parsed);
        } catch (const runtime_error &) {
            rejected = true;
        }
        require(rejected, "record corruption missed");
        data[pos] ^= 1;
    }
}

int main_impl(int argc, char **argv) {
    require(*reinterpret_cast<const u8 *>(header.data()) == layers, "little-endian CPU required");
    if (!getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(min(16, omp_get_max_threads()));
    if (argc == 2 && string(argv[1]) == "self-test") {
        test();
        cout << "{\"self_test\":true}\n";
        return 0;
    }
    require(argc == 5 && (string(argv[1]) == "build" || string(argv[1]) == "verify"),
            "usage: weight-delta {build|verify} CODER.idx OFFICIAL.idx PATCH, or weight-delta self-test");
    const string mode = argv[1];
    const string path = argv[4];
    auto coder = read_index(argv[2]), official = read_index(argv[3]);
    auto start = Clock::now();
    Stats stats;
    ifstream in;
    if (mode == "build") {
        require(!filesystem::exists(path), "output already exists: " + path);
        string tmp = path + ".tmp.XXXXXX";
        int fd = mkstemp(tmp.data());
        require(fd != -1, "cannot create temporary file");
        try {
            unique_ptr<FILE, int (*)(FILE *)> out(fdopen(fd, "wb"), fclose);
            require(bool(out), "fdopen failed");
            fd = -1;
            run(mode, coder, official, out.get(), in, stats, start);
            int rc = fclose(out.release());
            require(rc == 0 && filesystem::file_size(tmp) == stats.bytes, "output incomplete");
            require(link(tmp.c_str(), path.c_str()) == 0, "cannot publish patch (already exists?)");
        } catch (...) {
            if (fd >= 0)
                close(fd);
            unlink(tmp.c_str());
            throw;
        }
        unlink(tmp.c_str());
    } else {
        in.open(path, ios::binary);
        require(bool(in), "cannot open " + path);
        run(mode, coder, official, nullptr, in, stats, start);
    }
    cout << "{\"mode\":\"" << mode << "\",\"layers\":" << layers << ",\"records\":" << stats.records
         << ",\"patch_bytes\":" << stats.bytes << ",\"payload_bytes\":" << stats.payload
         << ",\"offset_bytes\":" << stats.index_bytes << ",\"max_record_bytes\":" << stats.largest
         << ",\"text_words\":" << stats.words + stats.shared << ",\"patched_words\":" << stats.words
         << ",\"fixed_words\":" << stats.shared << ",\"gate_words\":" << u64(gate) * layers * 2
         << ",\"changed_words\":" << stats.changed << ",\"seconds\":" << elapsed(start);
    if (mode == "verify")
        cout << ",\"forward_mismatches\":0,\"reverse_mismatches\":0";
    cout << "}\n";
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        return main_impl(argc, argv);
    } catch (const exception &e) {
        cerr << "weight-delta: " << e.what() << endl;
        return 1;
    }
}
