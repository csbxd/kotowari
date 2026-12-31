// Private, synchronous stdin/stdout RPC. Only the Python slot owner issues commands.
// A request can end between any two commands, including midway through prefill.
#include <random>
#include <iomanip>
#include <sstream>
struct Candidate {
    double value;
    int id;
};
struct Sampler {
    double temp, top_p, min_p, presence, frequency;
    int k, nprobs;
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
        counts[id]++;
        return id;
    }
};
struct Checkpoint {
    vector<unsigned char> window;
    vector<float> logits;
    float scale;
    int variant;
    void save(int v) {
        transfer_window(window, true);
        logits.resize(2 * V);
        for (auto &r : g)
            memcpy(logits.data() + r.id * V, r.cpu, V * 4);
        scale = control;
        variant = v;
    }
    void restore(int v) {
        REQ(scale == control && v == variant);
        transfer_window(window, false);
        for (auto &r : g)
            memcpy(r.cpu, logits.data() + r.id * V, V * 4);
    }
};
int worker() {
    vision::load();
    unordered_map<int, Checkpoint> cache;
    Sampler sampler;
    int variant = 0;
    cout << "ready" << endl;
    string cmd;
    while (cin >> cmd) {
        ostringstream reply;
        if (cmd == "begin") {
            media.clear();
            REQ(cin >> variant >> control);
            sampler.begin();
        } else if (cmd == "vision") {
            int offset, h, w;
            REQ(cin >> offset >> h >> w && cin.get() == '\n');
            media.push_back({offset, vision::encode(h, w)});
        } else if (cmd == "forward") {
            int pos, t, out;
            REQ(cin >> pos >> t >> out && cin.get() == '\n' && t > 0 && t <= chunk);
            vector<int> ids(t);
            REQ(cin.read((char *)ids.data(), 4 * t));
            record_features = true;
            step(ids.data(), pos, t, out);
            commit_taps(pos, t);
        } else if (cmd == "save" || cmd == "restore" || cmd == "drop") {
            int pos;
            REQ(cin >> pos);
            if (cmd == "save")
                cache[pos].save(variant);
            else if (cmd == "restore")
                cache.at(pos).restore(variant);
            else
                cache.erase(pos);
        } else if (cmd == "first") {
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
        } else if (cmd == "scores") {
            for (auto &r : g)
                cout.write((char *)r.cpu, V * 4);
        } else if (cmd == "features") {
            auto &x = media.back().rows;
            cout.write((char *)x.data(), x.size() * 4);
        } else if (cmd == "memory") {
            for (auto &r : g) {
                size_t fr, total;
                r.use();
                CHECK(cudaMemGetInfo(&fr, &total));
                reply << ' ' << fr;
            }
        } else
            REQ(false);
        cout << "ok" << reply.str() << endl;
    }
    return 0;
}
