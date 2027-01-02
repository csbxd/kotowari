// Exercise the production Sampler and worker loop. Only CUDA-side dependencies
// are stubbed. No model files, GPU or Python service dependencies are needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>
using namespace std;

#define REQ(x)                                                                                               \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                                          \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
#define CHECK(x) x
void cudaMemGetInfo(size_t *, size_t *) {
    throw runtime_error("unexpected CUDA call");
}
constexpr int H = 6656, V = 101024, DW = 16, cap = 1048576, chunk = 8192;
struct Rank {
    int id;
    float cpu[DW * V];
    void use() {}
} g[2] = {{0, {}}, {1, {}}};
struct Media {
    int start;
    vector<uint16_t> rows;
};
vector<Media> media;
bool record_features;
float control;
namespace delta {
// Test only the RPC boundary. Real weight equality is checked by the GPU audit.
struct {
    bool dual = false, official = false;
    bool enabled() const { return dual; }
} patch;
vector<bool> switches;
void select_model(bool official) {
    REQ(patch.enabled() && official != patch.official);
    switches.push_back(official);
    patch.official = official;
}
} // namespace delta
namespace vision {
void load() {}
vector<uint16_t> encode(int h, int w, int packed) {
    REQ(h == 4 && w == 10 && !packed);
    vector<uint16_t> rows(h * w / 4 * H);
    iota(rows.begin(), rows.end(), 0);
    return rows;
}
} // namespace vision
void transfer_window(vector<unsigned char> &, bool, int) {
    throw runtime_error("unexpected checkpoint");
}
vector<int> propose(int, int, int);
void step(const int *, int, int, int);
void commit_taps(int, int);
#include "../../cuda/worker.cuh"

void clear_row(int row) {
    for (auto &rank : g)
        fill_n(rank.cpu + row * V, V, -20.f);
}

void begin_test(Sampler &s, string params) {
    istringstream input(params);
    auto old = cin.rdbuf(input.rdbuf());
    s.begin();
    cin.rdbuf(old);
}

// Three leading scores 0, -1, -2. Each fixture leaves one or two candidates.
// Compare with the closed-form two-way CDF, without repeating the filter code.
void filters(string params, int support, int nprobs = 0) {
    Sampler s;
    const uint64_t seed = UINT64_MAX;
    begin_test(s, params + " 0 0 " + to_string(seed) + " " + to_string(nprobs));
    mt19937_64 engine(seed);
    int second = 0;
    for (int i = 0; i < 8; ++i) {
        double u = ldexp(double(engine() >> 11), -53);
        bool other = support == 2 && u * (1 + exp(-1 / s.temp)) >= 1;
        second += other;
        ostringstream reply;
        int id = s.sample(0, reply);
        REQ(id == (other ? V : 7) && s.rng == engine);
        if (nprobs) {
            // Reported scores are full-vocabulary log probabilities before
            // temperature/truncation, also when nprobs exceeds top_k.
            double normalizer = log(1 + exp(-1.) + exp(-2.) + (2 * V - 3) * exp(-20.));
            istringstream fields(reply.str());
            for (int expected : {id, 7, V, V + 1}) {
                int actual;
                double value;
                REQ(fields >> actual >> value);
                double logit = expected == 7 ? 0 : expected == V ? -1 : -2;
                REQ(actual == expected && abs(value - (logit - normalizer)) < 1e-9);
            }
        }
    }
    REQ(s.counts[7] == 8 - second && s.counts[V] == second);
    REQ(support == 1 || (second && second < 8));
}

void sampler_tests() {
    clear_row(0);
    g[0].cpu[7] = 0;
    g[1].cpu[0] = -1;
    g[1].cpu[1] = -2;
    // temperature, top_p, top_k, min_p
    filters("1 1 2 0", 2);
    filters("1 0.8 3 0", 2);
    filters("1 1 0 0.2", 2);
    filters("1 0.7 3 0.2", 1);
    filters("1 0.7 2 0", 1);
    filters("1 0 3 0", 1);
    filters("1e-300 1 3 0", 1); // all non-maximal weights underflow
    filters("1 1 3 1", 1);
    filters("2 1 1 0", 1, 3);
    filters("2 1 511 0.5", 2, 3);
    filters("2 1 512 0.5", 2);
    filters("2 1 202048 0.5", 2);

    Sampler s;
    auto penalties = [&](string params, vector<int> expected) {
        begin_test(s, "0 1 0 0 " + params + " 393 0");
        for (int id : expected) {
            ostringstream reply;
            REQ(s.sample(0, reply) == id && s.rng == mt19937_64(393));
        }
    };
    penalties("1.5 0", {7, V, 7, 7});
    penalties("0 1.5", {7, V, 7, V + 1});
    penalties("-1 1.5", {7, 7, V, V});
    penalties("2 -0.75", {7, V, 7, 7});
}

void begin_test() {
    // The same synthetic first row and seed must produce the same draw on every
    // begin, even after switching families. The first token is penalized on
    // the second sample, which checks that the following begin clears counts.
    clear_row(0);
    g[0].cpu[0] = g[1].cpu[0] = 0;
    const int first = mt19937_64(393)() >> 63 ? V : 0;
    ostringstream commands, replies;
    delta::patch.dual = true;
    replies << "ready delta1\n";
    for (auto request : {"0 0", "1 0.5", "2 0", "3 0", "3 2", "1 0", "3 1", "0 0"}) {
        commands << "begin " << request << " 1 1 2 1 1 0 393 0\nfirst\nfirst\n";
        replies << "ok\nok " << first << "\nok " << V - first << '\n';
    }
    istringstream input(commands.str());
    ostringstream output;
    auto in = cin.rdbuf(input.rdbuf());
    auto out = cout.rdbuf(output.rdbuf());
    REQ(worker() == 0);
    cin.rdbuf(in);
    cout.rdbuf(out);
    REQ(output.str() == replies.str());
    REQ(delta::switches == vector<bool>({true, false, true, false}));
    REQ(!delta::patch.official && control == 0);
    delta::patch.dual = false;
}

// Feed scripted causal rows to the production RPC. Expected tokens are known
// independently from a tie across ranks, or from the specified EOS position.
constexpr int start = 62;
const vector<int> plan{2, 1, 3, 8, 2};
const int final_index = accumulate(plan.begin(), plan.end(), 0);
vector<int> expected, commits;
int completed, block_index, end_id, width;

int request_limit(int done) {
    return end_id ? width : min(width, final_index - done);
}

vector<int> propose(int anchor, int pos, int limit) {
    REQ(pos == start + completed && anchor == expected.at(completed));
    REQ(limit == min(request_limit(completed), 64 - pos % 64));
    vector<int> block(limit, 999); // poison the first mismatch and all later rows
    int count = commits.at(block_index);
    REQ(count <= limit && completed + count < int(expected.size()));
    copy_n(expected.begin() + completed, count, block.begin());
    if (end_id && count < limit && completed + count + 1 == int(expected.size()))
        block.at(count) = end_id; // matched EOS must also break
    return block;
}

void row_scores(int row, int index) {
    clear_row(row);
    if (end_id && index + 1 == int(expected.size()))
        g[1].cpu[row * V + end_id - V] = 0;
    else
        for (auto &rank : g)
            rank.cpu[row * V + index] = 0;
}

void step(const int *block, int pos, int t, int out) {
    REQ(record_features && pos == start + completed && t == out);
    record_features = false;
    for (int j = 0; j < t; ++j) {
        if (j < commits.at(block_index))
            REQ(block[j] == expected.at(completed + j));
        row_scores(j, completed + j + 1);
    }
}

void commit_taps(int pos, int count) {
    REQ(pos == start + completed && count == commits.at(block_index));
    completed += count;
    ++block_index;
}

void rpc_test(int temp, int eos, int block_width, bool capture = false) {
    completed = block_index = 0;
    width = block_width;
    commits = width == 1 ? vector<int>(final_index, 1) : plan;
    end_id = eos;
    expected.clear();
    mt19937_64 engine(393);
    ostringstream commands, replies;
    // Constrained headers select only among the allowed IDs. A read of
    // tied scores must neither spend a draw nor penalize the first token.
    commands << "begin 0 0 " << temp << " 1 2 1 1 0 393 0\n"
             << "best 3 7 " << V << " 0\nbest 2 42 17\nfirst\n";
    replies << "ready\nok\nok 0\nok 17\nok";
    auto emit = [&]() {
        int i = expected.size();
        int token = (temp && engine() >> 63 ? V : 0) + i;
        if (end_id && i == final_index)
            token = end_id;
        expected.push_back(token);
        replies << ' ' << token;
    };
    auto write_row = [&](int i) {
        vector<float> row(2 * V, -20.f);
        if (end_id && i == final_index)
            row[end_id] = 0;
        else
            row[i] = row[V + i] = 0;
        replies.write(reinterpret_cast<const char *>(row.data()), 2 * V * sizeof(float));
    };
    auto scores = [&](int count) {
        if (!capture)
            return;
        commands << "sampled_scores " << count << '\n';
        replies << '\n';
        int end = expected.size();
        for (int i = end - count; i < end; ++i)
            write_row(i);
        replies << "ok";
    };
    emit();
    scores(1);
    for (int count : commits) {
        int done = expected.size() - 1;
        commands << "next " << expected.back() << ' ' << start + done << ' ' << request_limit(done) << '\n';
        replies << "\nok";
        for (int j = 0; j < count; ++j)
            emit();
        scores(count);
    }
    // With an EOS the last block can contain rejected rows; without one
    // it ends at the budget. A full live hit needs the last *committed*
    // row from each rank. It samples afresh using the new request's seed.
    commands << "resume " << start + final_index << " 0 0 1 1 2 1 1 0 393 0\nscores\nfirst\n";
    replies << "\nok\n";
    write_row(final_index);
    int first = (mt19937_64(393)() >> 63 ? V : 0) + final_index;
    replies << "ok\nok " << (end_id ? end_id : first);
    row_scores(0, 0);
    istringstream input(commands.str());
    ostringstream output;
    auto in = cin.rdbuf(input.rdbuf());
    auto out = cout.rdbuf(output.rdbuf());
    REQ(worker() == 0);
    cin.rdbuf(in);
    cout.rdbuf(out);
    REQ(block_index == int(commits.size()) && output.str() == replies.str() + "\n");
}

// Cover all 65536 two-byte inputs, including both zeros and all subnormals.
void features_test() {
    istringstream input("vision 0 4 10\nfeatures\n");
    ostringstream output;
    auto in = cin.rdbuf(input.rdbuf());
    auto out = cout.rdbuf(output.rdbuf());
    REQ(worker() == 0);
    cin.rdbuf(in);
    cout.rdbuf(out);
    string result = output.str(), prefix = "ready\nok\n";
    REQ(result.size() == prefix.size() + 10 * H * 4 + 3);
    REQ(result.substr(0, prefix.size()) == prefix && result.substr(result.size() - 3) == "ok\n");
    for (int j = 0; j < 10 * H; ++j) {
        uint32_t word;
        memcpy(&word, result.data() + prefix.size() + 4 * j, 4);
        REQ(word == (uint32_t(uint16_t(j)) << 16));
    }
}

int main() {
    sampler_tests();
    begin_test();
    features_test();
    for (int block_width : {1, 8, 16}) {
        rpc_test(0, 200001, block_width);
        rpc_test(1, 200008, block_width);
        rpc_test(1, 0, block_width); // budget, no EOS
    }
    rpc_test(1, 200008, 16, true); // all sampled logits, including the terminal row
    cout << "passed: host sampler and worker RPC with synthetic target rows\n";
}
