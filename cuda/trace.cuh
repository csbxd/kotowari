#pragma once

#ifndef KOTOWARI_TRACE
#define TRACE_PREFILL(...) ((void)0)
#else

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <initializer_list>
#include <sys/stat.h>
#include <type_traits>

// Single-threaded offline jobs. The opt-in full-window score test can
// separately collect global attention inputs using a diagnostic worker.
struct PrefillTrace {
    int job = 0;
    std::string root, dir;
    std::ofstream manifest;
    bool first;

    // Each modality has its own stream of normalized BF16 rows. Keep the exact
    // source bits in the trace and reject missing, excess or non-finite rows.
    std::vector<std::uint16_t> features(const std::vector<int> &ids, int placeholder, const char *env,
                                        const char *name) {
        auto path = std::getenv(env);
        size_t rows = std::count(ids.begin(), ids.end(), placeholder);
        REQ(bool(path) == bool(rows));
        if (!rows)
            return {};
        REQ(*path);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        std::vector<std::uint16_t> bits(rows * H);
        size_t size = bits.size() * sizeof(bits[0]);
        REQ(file.good() && size_t(file.tellg()) == size);
        file.seekg(0);
        REQ(file.read(reinterpret_cast<char *>(bits.data()), size));
        for (auto word : bits)
            REQ((word & 0x7f80u) != 0x7f80u);
        std::ofstream f(dir + "/" + name, std::ios::binary);
        f.write(reinterpret_cast<const char *>(bits.data()), size);
        f.close();
        REQ(f.good());
        manifest << (first ? "" : ",\n") << "\"" << name << "\":[" << rows << "," << H << "]";
        first = false;
        return bits;
    }

    template <class Media> void inject(const std::vector<int> &ids, std::vector<Media> &media) {
        REQ(media.empty());
        constexpr int image_id = 200092, video_id = 200091;
        auto images = features(ids, image_id, "KOTOWARI_TRACE_IMAGE", "image.bf16");
        auto videos = features(ids, video_id, "KOTOWARI_TRACE_VIDEO", "video.bf16");
        size_t image_at = 0, video_at = 0;
        // Walk prompt order, including adjacent runs of different modalities.
        // Text and timestamps split runs without resetting either source cursor.
        for (size_t j = 0; j < ids.size();) {
            int id = ids[j];
            size_t start = j++;
            if (id != image_id && id != video_id)
                continue;
            while (j < ids.size() && ids[j] == id)
                ++j;
            auto &bits = id == image_id ? images : videos;
            auto &at = id == image_id ? image_at : video_at;
            size_t n = (j - start) * H;
            REQ(at + n <= bits.size());
            media.push_back({int(start), {bits.begin() + at, bits.begin() + at + n}});
            at += n;
        }
        REQ(image_at == images.size() && video_at == videos.size());
    }

    template <class Media>
    void begin(const std::vector<int> &ids, int count, int spec, float sp, bool raw, int mode, int chunk,
               int &logits_rows, std::vector<Media> &media) {
        auto path = std::getenv("KOTOWARI_TRACE_DIR");
        if (!path)
            return;
        REQ(*path && ids.size() <= size_t(chunk) && count == 0 && spec == 0);
        logits_rows = int(ids.size());
        if (logits_rows > 128) {
            auto tail = std::getenv("KOTOWARI_TRACE_TAIL");
            REQ(tail);
            char *end;
            long n = std::strtol(tail, &end, 10);
            REQ(!*end && n >= 1 && n <= 128);
            logits_rows = int(n);
        }
        if (job == 0) {
            root = path;
            REQ(mkdir(root.c_str(), 0700) == 0);
        }
        dir = root + "/" + std::to_string(job++);
        for (auto sub : {"", "/rank0", "/rank1"})
            REQ(mkdir((dir + sub).c_str(), 0700) == 0);
        manifest.open(dir + "/manifest.tmp");
        REQ(manifest.good());
        manifest << "{\"format\":2,\"sp\":" << std::setprecision(9) << sp << ",\"raw\":" << int(raw)
                 << ",\"mode\":" << mode << ",\"logits_rows\":" << logits_rows << ",\"input_ids\":[";
        for (size_t i = 0; i < ids.size(); ++i)
            manifest << (i ? "," : "") << ids[i];
        manifest << "],\"shapes\":{\n";
        first = true;
        inject(ids, media);
    }

    // Record the actual device representation. No conversion, arithmetic or device allocation.
    template <typename T>
    void write(cudaStream_t s, int rank, int layer, const char *name, const T *src, int t,
               std::initializer_list<int> dims, int stride = 0) {
        static_assert(std::is_same_v<T, B> || std::is_same_v<T, float>);
        if (!manifest.is_open())
            return;
        char prefix[24] = {};
        if (layer >= 0)
            std::snprintf(prefix, sizeof(prefix), "layer.%02d.", layer);
        std::string file =
            "rank" + std::to_string(rank) + "/" + prefix + name + (std::is_same_v<T, B> ? ".bf16" : ".f32");
        size_t row = sizeof(T);
        for (int d : dims)
            row *= d;
        std::vector<unsigned char> bytes(t * row);
        CHECK(cudaMemcpy2DAsync(bytes.data(), row, src, stride ? stride * sizeof(T) : row, row, t,
                                cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        std::ofstream f(dir + "/" + file, std::ios::binary);
        f.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        f.close();
        REQ(f.good());
        manifest << (first ? "" : ",\n") << "\"" << file << "\":[" << t;
        for (int d : dims)
            manifest << "," << d;
        manifest << "]";
        first = false;
    }

    // These FP32 accumulators precede the model's BF16 cast. Keep them distinct
    // from the observable BF16 boundaries, including the post-softcap logits.
    void qkv_accumulators(cudaStream_t s, int rank, int i, const float *p, int t) {
        write(s, rank, i, "acc_q", p, t, {16, 128}, G);
        write(s, rank, i, "acc_k", p + A, t, {1, 128}, G);
        write(s, rank, i, "acc_v", p + A + 128, t, {1, 128}, G);
        write(s, rank, i, "acc_gate", p + A + 256, t, {16, 128}, G);
    }

    void attention_inputs(cudaStream_t s, int rank, int i, const B *q, const B *k, const B *v, int t) {
        write(s, rank, i, "q", q, t, {16, 128});
        write(s, rank, i, "k", k, t, {1, 128});
        write(s, rank, i, "v", v, t, {1, 128});
    }

    void mlp_accumulators(cudaStream_t s, int rank, int i, const float *p, int t) {
        write(s, rank, i, "acc_mlp_gate", p, t, {F}, F * 2);
        write(s, rank, i, "acc_up", p + F, t, {F}, F * 2);
    }

    // The synthetic full-window Rust test starts with a cold prefill. Keep
    // its token prefix only until the first serial decode row is observed.
    std::vector<int> prefix;
    std::string sample_root;
    bool sampled = false;
    void long_prompt(const int *ids, int pos, int t) {
        if (sampled)
            return;
        if (sample_root.empty()) {
            const char *path = std::getenv("KOTOWARI_TRACE_ATTN");
            if (!path)
                return;
            const char *test = std::getenv("KOTOWARI_FULL_SCORES");
            REQ(test && std::string(test) == "1" && !manifest.is_open());
            REQ(mkdir(path, 0700) == 0);
            sample_root = path;
        }
        if (pos == 0)
            prefix.clear();
        REQ(pos <= int(prefix.size()));
        prefix.resize(pos);
        prefix.insert(prefix.end(), ids, ids + t);
    }
    void long_context(cudaStream_t s, int rank, int layer, int pos, int t, const B *q, const B *k,
                      const B *v, const B *context) {
        if (sample_root.empty() || sampled || layer != 3)
            return;
        const int n = pos + t;
        if (n != 12288 && n != 69632 && n != 1044480 && n != 1048536 && n != 1048537)
            return;
        REQ(n == int(prefix.size()));
        PrefillTrace sample;
        sample.dir = sample_root + "/" + std::to_string(n);
        if (!rank) {
            REQ(mkdir(sample.dir.c_str(), 0700) == 0);
            std::ofstream file(sample.dir + "/prompt.bin", std::ios::binary);
            file.write(reinterpret_cast<const char *>(prefix.data()), n * sizeof(int));
            file.close();
            REQ(file.good());
        }
        auto path = sample.dir + "/rank" + std::to_string(rank);
        REQ(mkdir(path.c_str(), 0700) == 0);
        sample.manifest.open(path + "/shapes.json");
        REQ(sample.manifest.good());
        sample.manifest << "{";
        sample.first = true;
        sample.write(s, rank, layer, "q", q, t, {16, 128});
        sample.write(s, rank, layer, "k", k, n, {1, 128});
        sample.write(s, rank, layer, "v", v, n, {1, 128});
        sample.write(s, rank, layer, "context", context, t, {16, 128});
        sample.manifest << "}\n";
        sample.manifest.close();
        REQ(sample.manifest.good());
        sampled = rank == 1 && n == 1048537;
    }

    template <class Media> void commit(std::vector<Media> &media) {
        if (!manifest.is_open())
            return;
        media.clear();
        manifest << "\n}}\n";
        manifest.close();
        REQ(manifest.good());
        REQ(std::rename((dir + "/manifest.tmp").c_str(), (dir + "/manifest.json").c_str()) == 0);
        std::fprintf(stderr, "prefill trace saved in %s\n", dir.c_str());
    }
};

static PrefillTrace prefill_trace;
#define TRACE_PREFILL(...) prefill_trace.__VA_ARGS__
#endif
