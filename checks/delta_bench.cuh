// Offline acceptance on the real worker. Read back the actual decoded matrices
// and compare directly with both releases, outside the switch timer. This path
// is not reachable from the RPC command stream.
namespace delta_bench {
using Word = unsigned short;
constexpr size_t host_chunk = 4u << 20; // BF16 words

void require_equal(const void *left, const void *right, size_t n, int tensor) {
    if (memcmp(left, right, 2 * n)) {
        auto a = (const Word *)left, b = (const Word *)right;
        size_t i = 0;
        while (i < n && a[i] == b[i])
            ++i;
        fprintf(stderr, "weight mismatch tensor=%d local_word=%zu expected=%04x actual=%04x\n", tensor, i,
                unsigned(a[i]), unsigned(b[i]));
        exit(1);
    }
}

void read_gpu(Rank &r, Matrix m, vector<Word> &out) {
    r.use();
    size_t count = size_t(m.n) * m.k;
    out.resize(count);
    int blocks = count / 256;
    if (m.packed)
        unpack<false><<<(blocks + 3) / 4, 128, 0, r.s>>>(m.data, blocks, (uint4 *)r.wbuf, nullptr);
    else
        r.d2d(r.wbuf, m.data, 2 * count);
    CHECK(cudaMemcpyAsync(out.data(), r.wbuf, count * 2, cudaMemcpyDeviceToHost, r.s));
    r.sync();
}

// The vision tower is staged in host memory. Compare the actual loaded groups
// with the corresponding release, not just the two on-disk files.
void check_vision(const string &index) {
    ifstream in(index);
    size_t words = 0, tensors = 0;
    vector<Word> expected(host_chunk);
    for (int i = 0; i < 53; i++) {
        const auto &group = vision::groups[i];
        if (i > 0 && i < 51) {
            bool full;
            REQ(in >> full && full == group.full);
        }
        size_t offset = 0;
        for (auto begin : group.offset) {
            Source f;
            REQ(in >> f.path >> f.offset >> f.n >> f.k);
            REQ(begin == offset && f.n > 0 && f.k > 0);
            size_t n = size_t(f.n) * f.k;
            REQ(offset + n <= group.size);
            for (size_t j = 0; j < n; j += host_chunk) {
                size_t take = min(n - j, host_chunk);
                f.read(expected.data(), j * 2, take * 2);
                require_equal(expected.data(), group.host + offset + j, take, 627 + tensors);
            }
            ++tensors;
            offset += n;
        }
        REQ(offset == group.size);
        words += offset;
    }
    in >> ws;
    REQ(in.eof() && tensors == 809 && words == 1921845760ULL);
}

// One complete pass in model.idx order. The two devices hold complementary
// row/column slices, except that both carry all normalization vectors.
void audit(const vector<Source> &ref, const string &vision_index, const char *tag) {
    const double start = now();
    REQ(ref.size() == 627);
    int at = 0;
    size_t total = 0;
    vector<Word> expected(host_chunk), data[2];
    auto next = [&]() {
        const auto &f = ref.at(at);
        const auto &base = files.at(at);
        REQ(f.n == base.n && f.k == base.k);
        total += size_t(f.n) * f.k;
        ++at;
        return f;
    };
    auto compare_contiguous = [&](Source f, size_t offset, const void *buffer, size_t n) {
        for (size_t begin = 0; begin < n; begin += host_chunk) {
            size_t take = min(n - begin, host_chunk);
            f.read(expected.data(), (offset + begin) * 2, take * 2);
            require_equal(expected.data(), (const Word *)buffer + begin, take, at - 1);
        }
    };
    auto norm = [&](int layer, int field) {
        auto f = next();
        REQ(f.n == 1 && f.k == H);
        f.read(expected.data());
        for (auto &r : g) {
            r.use();
            const B *ptr = layer < 0 ? r.finalw : r.L[layer].norm[field];
            CHECK(cudaMemcpy(input, ptr, H * 2, cudaMemcpyDeviceToHost));
            require_equal(expected.data(), input, H, at - 1);
        }
    };
    auto first = next();
    compare_contiguous(first, 0, embed, size_t(first.n) * first.k);
    norm(-1, 0);
    for (int l = 0; l < 52; l++) {
        for (int j = 0; j < 4; j++)
            norm(l, j);
        for (int group = 0; group < 4; group++) {
            for (auto &r : g) {
                auto &z = r.L[l];
                Matrix m[] = {z.qg, z.o, z.up, z.down};
                read_gpu(r, m[group], data[r.id]);
            }
            int parts[] = {4, 1, 2, 1};
            size_t cursor = 0;
            for (int j = 0; j < parts[group]; j++) {
                auto f = next();
                size_t half = size_t(f.n) * f.k / 2;
                REQ(data[0].size() == data[1].size() && cursor + half <= data[0].size());
                if (group == 0 || group == 2) {
                    for (int rank = 0; rank < 2; rank++)
                        compare_contiguous(f, rank * half, data[rank].data() + cursor, half);
                } else {
                    const int width = f.k / 2, step = host_chunk / f.k;
                    for (int row = 0; row < f.n; row += step) {
                        int rows = min(f.n - row, step);
                        f.read(expected.data(), size_t(row) * f.k * 2, size_t(rows) * f.k * 2);
                        for (int i = 0; i < rows; i++)
                            for (int rank = 0; rank < 2; rank++)
                                require_equal(expected.data() + size_t(i) * f.k + rank * width,
                                              data[rank].data() + cursor + size_t(row + i) * width, width,
                                              at - 1);
                    }
                }
                cursor += half;
            }
            REQ(cursor == data[0].size());
        }
        if (l % 10 == 0)
            fprintf(stderr, "check=%s layer=%d\n", tag, l);
    }
    auto head = next();
    size_t words = size_t(V / 4) * H;
    for (auto &r : g) {
        for (int j = 0; j < 4; j++) {
            read_gpu(r, r.head[j], data[r.id]);
            REQ(words == data[r.id].size());
            compare_contiguous(head, (4 * r.id + j) * words, data[r.id].data(), words);
        }
    }
    REQ(at == 627 && total == 27854780928ULL);
    check_vision(vision_index);
    printf("{\"audit\":\"%s\",\"text_tensors\":%d,\"text_words\":%zu,\"vision_tensors\":809,"
           "\"vision_words\":1921845760,\"different\":0,\"seconds\":%.6f}\n",
           tag, at, total, now() - start);
    fflush(stdout);
}

void snapshot(const char *tag) {
    for (auto &r : g) {
        delta::fence(r);
        size_t free, total;
        CHECK(cudaMemGetInfo(&free, &total));
        printf("{\"memory\":\"%s\",\"rank\":%d,\"allocated\":%zu,\"free\":%zu,\"total\":%zu}\n", tag, r.id,
               r.bytes, free, total);
    }
    fflush(stdout);
}

int run(const char *path, int pairs) {
    REQ(delta::patch.enabled() && !delta::patch.official && pairs >= 2 && pairs <= 1000);
    const string dir = string(path) + "/";
    ifstream f(dir + "model.idx");
    vector<Source> official;
    Source src;
    while (f >> src.path >> src.offset >> src.n >> src.k)
        official.push_back(src);
    REQ(f.eof() && official.size() == 627);
    vector<Source> coder(files.begin(), files.begin() + 627);
    auto flip = [](bool target, int pair) {
        double begin = now();
        delta::select_model(target);
        double ms = (now() - begin) * 1000;
        printf("{\"pair\":%d,\"to\":\"%s\",\"ms\":%.6f}\n", pair, target ? "official" : "coder393", ms);
        fflush(stdout);
    };
    snapshot("before");
    flip(true, 0);
    snapshot("first_forward");
    audit(official, dir + "vision.idx", "official_first");
    flip(false, 0);
    audit(coder, "vision.idx", "coder_first");
    snapshot("warm");
    for (int i = 1; i <= pairs; ++i) {
        flip(true, i);
        flip(false, i);
    }
    snapshot("roundtrips");
    audit(coder, "vision.idx", "coder_after_roundtrips");
    flip(true, -1);
    audit(official, dir + "vision.idx", "official_after_roundtrips");
    snapshot("end");
    return 0;
}
} // namespace delta_bench
