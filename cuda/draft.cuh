// Both devices publish FP32 partials. Alternate receive buffers at
// successive barriers so no producer can overwrite a live operand.
template <class Produce, class Consume> void draft_sum(int slot, int t, Produce produce, Consume consume) {
    for (auto &r : g) {
        r.use();
        produce(r);
        auto &other = g[1 - r.id];
        CHECK(cudaMemcpyPeerAsync(other.peer[slot], other.id, r.partial, r.id, t * H * 4, r.s));
        CHECK(cudaEventRecord(r.done, r.s));
    }
    for (auto &r : g) {
        r.use();
        CHECK(cudaStreamWaitEvent(r.s, g[1 - r.id].done, 0));
        consume(r);
    }
}
__global__ void sum_partials(float *x, const float *a, const float *b) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    x[j] = a[j] + b[j];
}
void commit_taps(int pos, int t) {
    if (t > 2048) {
        pos += t - 2048;
        t = 2048;
    }
    draft_sum(
        0, t, [&](Rank &r) { r.mat(r.d.fc, r.d.feature, r.partial, t); },
        [&](Rank &r) {
            sum_partials<<<t * H / 256, 256, 0, r.s>>>(r.d.x, r.partial, r.peer[0]);
            r.draft_commit_local(pos, t);
        });
    for (auto &r : g) {
        r.use();
        REQ(r.errors() == 0);
    }
}
vector<int> propose(int anchor, int pos, int limit) {
    vector<int> tokens{anchor};
    if (limit <= 1)
        return tokens;
    int t = limit;
    for (int j = 0; j < t; j++)
        memcpy(input + j * H, embed + size_t(j ? 201818 : anchor) * H, H * 2);
    for (auto &r : g) {
        r.use();
        r.h2d(r.hidden, input, t * H * 2);
        convert_input<<<t * H / 256, 256, 0, r.s>>>(r.hidden, r.d.x);
    }
    for (int i = 0; i < 5; i++)
        for (int ff = 0; ff < 2; ff++) {
            draft_sum(
                ff, t, [&](Rank &r) { r.draft_branch(pos, t, i, ff); },
                [&](Rank &r) {
                    conv_side<<<t * H / 256, 256, 0, r.s>>>(nullptr, nullptr, r.d.layer[i].base[ff],
                                                            r.d.coeff, r.partial, r.peer[ff], r.d.x);
                });
        }
    for (auto &r : g) {
        r.use();
        r.draft_scores(t - 1);
    }
    for (auto &r : g) {
        r.use();
        REQ(r.errors() == 0);
    }
    for (int j = 0; j < t - 1; j++) {
        // Full-vocabulary top 16 plus DFlash-2's transition correction.
        pair<float, int> top[16];
        for (auto &p : top)
            p = {-INFINITY, 0};
        for (auto &r : g) {
            float *u = r.cpu + j * V;
            for (int i = 0; i < V; i++)
                if (u[i] > top[15].first) {
                    int k = 15;
                    while (k > 0 && u[i] > top[k - 1].first) {
                        top[k] = top[k - 1];
                        --k;
                    }
                    top[k] = {u[i], i + r.id * V};
                }
        }
        float best = -INFINITY;
        int id = -1;
        for (auto candidate : top) {
            auto b = predecessor + tokens.back() * 256, c = successor + candidate.second * 256;
            auto s = g[0].cpu + DW * V + j * 256;
            float score = 0;
            for (int k = 0; k < 256; k++)
                score += float(b[k]) * s[k] * float(c[k]);
            score += candidate.first;
            if (score > best) {
                id = candidate.second;
                best = score;
            }
        }
        REQ(id >= 0);
        tokens.push_back(id);
    }
    return tokens;
}
