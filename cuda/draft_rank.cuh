Draft d;
size_t draftbytes = 0;
B *copy_weight() {
    auto f = files.at(cur++);
    B *buf = alloc<B>(f.n * f.k);
    f.read(staging);
    h2d(buf, staging, f.n * f.k * 2);
    sync();
    return buf;
}
void init_draft() {
    REQ(chunk >= 2048);
    size_t prev = bytes;
    cur++;
    d.fc = load(1, true);
    d.ctxnorm = copy_weight();
    d.norm = copy_weight();
    for (auto &l : d.layer) {
        for (int j = 0; j < 2; j++) {
            l.gain[j] = copy_weight();
            l.base[j] = copy_weight();
            l.conv[j] = load(1, false, -1, true);
        }
        l.qn = copy_weight();
        l.kn = copy_weight();
        l.query = load(1);
        l.kv = load(2);
        l.o = load(1, true);
        l.up = load(2);
        l.down = load(1, true);
    }
    if (id == 0) {
        d.selector = load(1, false, -1, true);
        predecessor = new B[V * 2 * 256];
        successor = new B[V * 2 * 256];
        files.at(cur++).read(predecessor);
        files.at(cur++).read(successor);
        REQ(cur == files.size());
    }
    draftbytes = bytes - prev;
    for (auto &l : d.layer) {
        l.k = alloc<B>(2048 * DK);
        l.v = alloc<B>(2048 * DK);
    }
    d.feature = alloc<B>(2048 * DH);
    // Proposal scratch is live only in draft_branch and its following
    // conv_side. Keep it between the DW-row activation and q/hidden.
    constexpr int kv = (2048 + DW) * DK;
    constexpr int end = DW * F + 2 * kv + 2 * (DC * DW + 128 * 16);
    static_assert(end <= 2048 * A && end <= 2048 * (F - H));
    d.key = a + DW * F;
    d.value = d.key + kv;
    d.coeff = reinterpret_cast<float *>(d.value + kv);
    lse = d.coeff + DC * DW; // flashdraft, 16 heads by 128 padded query rows
    fprintf(stderr, "draft rank=%d weights=%zu kv=%d scratch=%zu\n", id, draftbytes, 2048 * DK * 4 * 5,
            bytes - prev - draftbytes - 2048 * DK * 4 * 5);
}
void draft_commit_local(int pos, int t) {
    norm<false><<<t, 512, 0, s>>>(d.x, hidden, nullptr, d.ctxnorm, bad);
    for (auto &l : d.layer) {
        mat(l.kv, hidden, p, t);
        draft_rope<<<dim3(t, 4), 64, 0, s>>>(p, l.kn, l.k, l.v, pos, true);
    }
}
void draft_branch(int pos, int t, int layer, int ff) {
    auto &l = d.layer[layer];
    norm<false><<<t, 512, 0, s>>>(d.x, hidden, nullptr, l.gain[ff], bad);
    mat(l.conv[ff], hidden, d.coeff, t);
    conv_side<<<t * H / 256, 256, 0, s>>>(hidden, a, l.base[ff], d.coeff, nullptr, nullptr, nullptr);
    if (ff) {
        mat(l.up, a, p, t);
        activation<true><<<(t * F + 255) / 256, 256, 0, s>>>(p, a, t * F);
        mat(l.down, a, partial, t);
    } else {
        mat(l.query, a, p, t);
        draft_rope<<<dim3(t, 16), 64, 0, s>>>(p, l.qn, q, nullptr, pos, false);
        mat(l.kv, a, p, t);
        int prev = min(pos, 2047), at = (pos - prev) % 2048, first = min(2048 - at, prev);
        for (int kv = 0; kv < 2; kv++) {
            B *src = kv ? l.v : l.k, *dst = kv ? d.value : d.key;
            if (first)
                d2d(dst, src + at * DK, first * DK * 2);
            if (prev > first)
                d2d(dst + first * DK, src, (prev - first) * DK * 2);
        }
        draft_rope<<<dim3(t, 4), 64, 0, s>>>(p, l.kn, d.key + prev * DK, d.value + prev * DK, pos, false);
        flashdraft(q, d.key, d.value, a, lse, t, prev + t, s);
        mat(l.o, a, partial, t);
    }
}
void draft_scores(int count) {
    norm<false><<<count, 512, 0, s>>>(d.x + H, hidden, nullptr, d.norm, bad);
    for (int i = 0; i < 4; i++) {
        mat(head[i], hidden, p, count);
        CHECK(cudaMemcpy2DAsync(scores + i * (V / 4), V * 4, p, V, V, count, cudaMemcpyDeviceToDevice, s));
    }
    CHECK(cudaMemcpyAsync(cpu, scores, count * V * 4, cudaMemcpyDeviceToHost, s));
    if (id == 0) {
        mat(d.selector, hidden, p, count);
        CHECK(cudaMemcpyAsync(cpu + DW * V, p, count * 256 * 4, cudaMemcpyDeviceToHost, s));
    }
}
