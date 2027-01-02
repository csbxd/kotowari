// Private, synchronous stdin/stdout RPC. Only the Rust slot owner issues commands.
// A request can end between any two commands, including midway through prefill.
#include <random>
#include <iomanip>
#include <sstream>
#ifdef KOTOWARI_TRACE
#include "state_trace.cuh"
#endif
struct Candidate {
    double value;
    int id;
};
struct Sampler {
    double temp, top_p, min_p, presence, frequency;
    int k, nprobs;
    int sampled_rows = 0;
    mt19937_64 rng;
    vector<int> counts;
    vector<Candidate> items;
    void begin() {
        uint64_t seed;
        REQ(cin >> temp >> top_p >> k >> min_p >> presence >> frequency >> seed >> nprobs);
        counts.assign(2 * V, 0);
        rng.seed(seed);
    }
    int sample(int row, ostringstream &reply) {
        auto before = [](const Candidate &a, const Candidate &b) {
            return a.value > b.value || (a.value == b.value && a.id < b.id);
        };
        items.clear();
        Candidate best{-INFINITY, -1};
        bool penalties = presence != 0 || frequency != 0;
        bool collect = temp > 0 || nprobs;
        for (auto &r : g) {
            const float *logits = r.cpu + row * V;
            for (int j = 0; j < V; j++) {
                int id = j + r.id * V;
                double z = logits[j];
                if (penalties && counts[id])
                    z -= presence + frequency * counts[id];
                Candidate item{z, id};
                if (collect)
                    items.push_back(item);
                if (z > best.value)
                    best = item;
            }
        }
        int id = best.id;
        if (collect) {
            int size = items.size(), kept = k > 0 ? min(k, size) : size;
            int need = max(nprobs, temp ? kept : 1);
            double logz = 0;
            if (nprobs) {
                for (auto c : items)
                    logz += exp(c.value - best.value);
                logz = log(logz) + best.value;
            }
            if (need < 512)
                partial_sort(items.begin(), items.begin() + need, items.end(), before);
            else {
                if (need < size)
                    nth_element(items.begin(), items.begin() + need, items.end(), before);
                sort(items.begin(), items.begin() + need, before);
            }
            double value = best.value;
            if (temp > 0) {
                // Apply min-p relative to the maximum, then nucleus on the remaining mass.
                double sum = 0;
                int n = 0;
                for (; n < kept; n++) {
                    double w = exp((items[n].value - best.value) / temp);
                    if (w < min_p || w == 0)
                        break;
                    sum += w;
                }
                if (top_p < 1) {
                    double target = top_p * sum;
                    sum = 0;
                    for (int i = 0; i < n; i++) {
                        sum += exp((items[i].value - best.value) / temp);
                        if (sum >= target) {
                            n = i + 1;
                            break;
                        }
                    }
                }
                // Exactly one draw per emitted target token. Draft proposals never touch rng.
                double u = ldexp(double(rng() >> 11), -53) * sum;
                for (int i = 0; i < n; i++) {
                    u -= exp((items[i].value - best.value) / temp);
                    if (u < 0 || i == n - 1) {
                        id = items[i].id;
                        value = items[i].value;
                        break;
                    }
                }
            }
            if (nprobs) {
                reply << ' ' << id << ' ' << setprecision(12) << value - logz;
                for (int j = 0; j < nprobs; j++)
                    reply << ' ' << items[j].id << ' ' << items[j].value - logz;
            }
        }
        if (!nprobs)
            reply << ' ' << id;
        sampled_rows = row + 1;
        counts[id]++;
        return id;
    }
};
struct Checkpoint {
    vector<unsigned char> window;
    vector<float> logits;
    float scale;
    int variant;
    void save(int v, int pos) {
        transfer_window(window, true, pos);
        logits.resize(2 * V);
        for (auto &r : g)
            memcpy(logits.data() + r.id * V, r.cpu, V * 4);
        scale = control;
        variant = v;
    }
    void restore(int v, int pos) {
        REQ(scale == control && v == variant);
        transfer_window(window, false, pos);
        for (auto &r : g)
            memcpy(r.cpu, logits.data() + r.id * V, V * 4);
    }
};
int worker() {
    vision::load();
    unordered_map<int, Checkpoint> cache;
    Sampler sampler;
#ifdef KOTOWARI_TRACE
    StateTrace state;
#endif
    int variant = 0, forwarded = 0, logit_row = -1;
    cout << (delta::patch.enabled() ? "ready delta1" : "ready") << endl;
    string cmd;
    while (cin >> cmd) {
        ostringstream reply;
        if (cmd == "begin") {
            media.clear();
            forwarded = 0;
            logit_row = -1;
            REQ(cin >> variant >> control);
            REQ(variant >= 0 && variant <= 3);
            REQ((variant & 1) ? (isfinite(control) && control >= 0 && control <= 2) : control == 0);
            sampler.begin();
            // The Rust slot drops incompatible checkpoints before begin.
            if ((variant >= 2) != delta::patch.official) {
                REQ(cache.empty());
                delta::select_model(variant >= 2);
            }
        } else if (cmd == "resume") {
            // Keep the target and draft rings in place. A new request still
            // starts a fresh random stream and has no pending vision payload.
            int pos, v;
            float scale;
            REQ(cin >> pos >> v >> scale);
            REQ(pos > 0 && pos == forwarded && v == variant && scale == control && logit_row >= 0);
            media.clear();
            sampler.begin();
            // On an exact hit, first/best/scores/save expect the prompt's
            // last raw logits at row zero, even after partial verification.
            if (logit_row)
                for (auto &r : g)
                    memcpy(r.cpu, r.cpu + logit_row * V, V * sizeof(float));
            logit_row = 0;
        } else if (cmd == "vision") {
            int offset, h, w, packed = 0;
            REQ(cin >> offset >> h >> w);
            if (cin.peek() == ' ')
                REQ(cin >> packed);
            REQ(cin.get() == '\n');
            // Images can be supplied lazily at the first chunk that uses
            // them. Release only fully consumed rows, including after a hit.
            media.erase(remove_if(media.begin(), media.end(), [&](const Media &m) {
                return m.start + int(m.rows.size() / H) <= forwarded;
            }), media.end());
            media.push_back({offset, vision::encode(h, w, packed)});
        } else if (cmd == "forward") {
            int pos, t, out;
            REQ(cin >> pos >> t >> out && cin.get() == '\n' && t > 0 && t <= chunk);
            vector<int> ids(t);
            REQ(cin.read((char *)ids.data(), 4 * t));
            record_features = true;
            step(ids.data(), pos, t, out);
            commit_taps(pos, t);
            forwarded = pos + t;
            logit_row = out ? out - 1 : -1;
        } else if (cmd == "save" || cmd == "restore" || cmd == "drop") {
            int pos;
            REQ(cin >> pos && pos > 0 && pos <= cap);
            if (cmd == "save")
                cache[pos].save(variant, pos);
            else if (cmd == "restore") {
                cache.at(pos).restore(variant, pos);
                forwarded = pos;
                logit_row = 0;
            } else
                cache.erase(pos);
        } else if (cmd == "first") {
#ifdef KOTOWARI_TRACE
            state.first(forwarded, variant);
#endif
            sampler.sample(0, reply);
        } else if (cmd == "next") {
            int anchor, pos, limit;
            REQ(cin >> anchor >> pos >> limit && limit >= 1 && limit <= DW);
            // A block must never change the global split-KV partition of its first row.
            limit = min({limit, 64 - pos % 64, cap - pos});
            auto block = propose(anchor, pos, limit);
            record_features = true;
            step(block.data(), pos, limit, limit);
            int commit = 0;
            for (int j = 0; j < limit; j++) {
                int id = sampler.sample(j, reply);
                commit++;
                if (j + 1 == limit || id != block[j + 1] || id == 200008 || id == 200001)
                    break;
            }
            // The last sampled id is the next anchor. No rejected row enters draft KV.
            commit_taps(pos, commit);
            forwarded = pos + commit;
            logit_row = commit - 1;
        } else if (cmd == "best") {
            // Constrained tool headers rarely need more than a few branches.
            // Keep the complete vocabulary on this side of the pipe.
            int n, best = -1;
            float score = -INFINITY;
            REQ(cin >> n && n > 0 && n <= 2 * V);
            for (int i = 0; i < n; ++i) {
                int id;
                REQ(cin >> id && id >= 0 && id < 2 * V);
                float value = g[id / V].cpu[id % V];
                if (value > score || (value == score && id < best)) {
                    best = id;
                    score = value;
                }
            }
            REQ(best >= 0);
            reply << ' ' << best;
        } else if (cmd == "scores") {
            for (auto &r : g)
                cout.write((char *)r.cpu, V * 4);
        } else if (cmd == "sampled_scores") {
            // Only the immediately preceding first/next, never a rejected suffix.
            // commit_taps leaves the target's host score buffers untouched.
            int rows;
            REQ(cin >> rows && rows > 0 && rows <= DW && rows == sampler.sampled_rows);
            for (int j = 0; j < rows; ++j)
                for (auto &r : g)
                    cout.write((char *)(r.cpu + j * V), V * 4);
        } else if (cmd == "features") {
            // The diagnostic RPC still returns FP32. Widen exactly, one
            // row at a time, without keeping a second full image on host.
            REQ(!media.empty());
            const auto &x = media.back().rows;
            REQ(x.size() % H == 0);
            vector<uint32_t> row(H);
            for (size_t at = 0; at < x.size(); at += H) {
                for (int j = 0; j < H; ++j)
                    row[j] = uint32_t(x[at + j]) << 16;
                cout.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(uint32_t));
            }
        } else if (cmd == "memory") {
            for (auto &r : g) {
                size_t fr, total;
                r.use();
                CHECK(cudaMemGetInfo(&fr, &total));
                reply << ' ' << fr;
            }
        } else
            REQ(false);
#ifdef KOTOWARI_TRACE
        if (cmd == "begin" || cmd == "resume" || cmd == "restore")
            state.restored = forwarded;
#endif
        if (cmd != "first" && cmd != "next")
            sampler.sampled_rows = 0;
        cout << "ok" << reply.str() << endl;
    }
    return 0;
}
