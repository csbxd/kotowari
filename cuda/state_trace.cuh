// Only included by the trace build. Check the five long prefill states of
// slot::step_scores::committed before the sampler can consume their logits.
#pragma once

#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

struct StateTrace {
    const char *root = std::getenv("KOTOWARI_TRACE_STATE");
    int fd = -1, pass = 0, restored = 0, fork = 0;
    size_t verified_prefix = 0;

    StateTrace() {
        if (!root)
            return;
        for (auto flag : {"KOTOWARI_RUN_GPU_TESTS", "KOTOWARI_FULL_SCORES"}) {
            auto value = std::getenv(flag);
            REQ(value && !std::strcmp(value, "1"));
        }
        REQ(*root && draft_enabled && mkdir(root, 0700) == 0);
        std::string path = std::string(root) + "/kv.XXXXXX";
        fd = mkstemp(path.data());
        // Unlink before writing any raw KV or score data.
        REQ(fd >= 0 && unlink(path.c_str()) == 0);
    }

    void first(int n, int variant) {
        if (!root || n != cap - 40)
            return;
        REQ(pass < 5 && variant == 0 && control == 0);
        // Cold archive, full hit, edited tail, full hit, uncached edited tail.
        if (pass == 2) {
            REQ(restored > 0 && restored <= n - 4096);
            fork = restored;
        } else {
            REQ(restored == (pass == 1 || pass == 3 ? n : 0));
        }
        static_assert(sizeof(off_t) >= 8 && sizeof(B) == 2 && sizeof(float) == 4);
        constexpr size_t block = 4 << 20;
        enum Region { GlobalKV, WindowKV, DraftKV, Logits };
        std::vector<unsigned char> data(block), previous(block);
        size_t bytes[4]{};
        bool changed[4]{};
        off_t cursor = 0;
        auto visit = [&](Region region, const void *address, size_t size) {
            auto src = static_cast<const unsigned char *>(address);
            for (size_t offset = 0; offset < size; offset += block) {
                size_t len = std::min(block, size - offset);
                if (region == Logits)
                    std::memcpy(data.data(), src + offset, len);
                else
                    CHECK(cudaMemcpy(data.data(), src + offset, len, cudaMemcpyDeviceToHost));
                if (pass) {
                    REQ(pread(fd, previous.data(), len, cursor) == ssize_t(len));
                    bool equal = !std::memcmp(data.data(), previous.data(), len);
                    if (pass != 2)
                        REQ(equal);
                    changed[region] |= !equal;
                    // The edit must leave the restored global prefix intact,
                    // even if the cut falls in the middle of this buffer.
                    size_t shared = size_t(fork) * 128 * sizeof(B);
                    if (pass == 2 && region == GlobalKV && offset < shared) {
                        size_t common = std::min(len, shared - offset);
                        REQ(!std::memcmp(data.data(), previous.data(), common));
                        verified_prefix += common;
                    }
                }
                if (pass == 0 || pass == 2)
                    REQ(pwrite(fd, data.data(), len, cursor) == ssize_t(len));
                cursor += len;
            }
            bytes[region] += size;
        };
        for (auto &r : g) {
            r.use();
            r.sync();
            for (int i = 0; i < 52; ++i)
                for (auto p : {r.L[i].k, r.L[i].v}) {
                    bool global = i % 4 == 3;
                    visit(global ? GlobalKV : WindowKV, p, size_t(global ? n : RING) * 128 * sizeof(B));
                }
            for (auto &layer : r.d.layer)
                for (auto p : {layer.k, layer.v})
                    visit(DraftKV, p, size_t(2048) * DK * sizeof(B));
            visit(Logits, r.cpu, V * sizeof(float));
        }
        if (pass == 2) {
            REQ(verified_prefix == size_t(fork) * 13 * 4 * 128 * sizeof(B));
            REQ(changed[GlobalKV] && changed[Logits]);
        }
        if (pass == 0 || pass == 2)
            REQ(fdatasync(fd) == 0);
        if (++pass != 5)
            return;
        REQ(close(fd) == 0);
        // The Rust test terminates the worker after use. Publish while it
        // is still running. The score test must also pass independently.
        std::string file = std::string(root) + "/state.json", temp = file + ".tmp";
        std::ofstream out(temp);
        out << "{\"test\":\"state\",\"prompt\":" << n << ",\"restored\":[0," << n << "," << fork << "," << n
            << ",0],\"bytes\":{\"global_kv\":" << bytes[GlobalKV] << ",\"swa_kv\":" << bytes[WindowKV]
            << ",\"draft_kv\":" << bytes[DraftKV] << ",\"logits\":" << bytes[Logits]
            << "},\"bytes_per_state\":" << cursor << ",\"edited_prefix_bytes\":" << verified_prefix
            << ",\"changed_controls\":[\"global_kv\",\"logits\"],\"equal_pairs\":[[0,1],[2,3],[2,4]],"
               "\"passed\":true}"
               "\n";
        out.close();
        REQ(out.good() && std::rename(temp.c_str(), file.c_str()) == 0);
    }
};
