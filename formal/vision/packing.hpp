// Host model for row-local calls. Pointers become disjoint integer address
// spaces (in BF16 words), launches pass the grid and thread counts explicitly.
#define CHECK(x) (x)
#define REQ(x) require(bool(x), "vision RPC")
#define VTRACE(...) ((void)0)

// Run the upload loop between the real event calls. Use maximal groups
// and track the most recently recorded generation of each reusable event.
static void weight_banks() {
    enum Phase { Free, Uploading, Ready, Active, Consumed, Finished };
    struct {
        int owner = -1;
        Phase phase = Free;
    } bank[2];
    struct {
        int host;
        int size = BANK;
        vector<int> offset = {0, BANK - 1};
    } groups[53];
    for (int i = 0; i < 53; ++i)
        groups[i].host = i;
    struct {
        int s = 0, link = 1, wbuf = 37;
    } r;
    int stream = r.s, copied[2] = {2, 3}, finished[2] = {4, 5};
    int writes = 0, reads = 0;
    constexpr int cudaMemcpyHostToDevice = 6;
    auto cudaStreamWaitEvent = [&](int s, int event, int) {
        if (s == r.link) {
            int b = writes % 2;
            require(writes >= 2 && event == finished[b] && bank[b].owner == writes - 2 &&
                        bank[b].phase == Finished,
                    "wait for previous bank use");
            bank[b].phase = Free;
        } else {
            int b = reads % 2;
            require(s == stream && event == copied[b] && bank[b].owner == reads && bank[b].phase == Ready,
                    "wait for weight upload");
            bank[b].phase = Active;
        }
    };
    auto cudaMemcpyAsync = [&](int dst, int src, int bytes, int kind, int s) {
        int b = writes % 2;
        require(s == r.link && kind == cudaMemcpyHostToDevice && src == writes && bank[b].phase == Free &&
                    bytes == 2 * BANK && dst == r.wbuf + b * BANK,
                "bank upload domain");
        bank[b] = {writes, Uploading};
    };
    auto cudaEventRecord = [&](int event, int s) {
        if (s == r.link) {
            int b = writes % 2;
            require(event == copied[b] && bank[b].phase == Uploading, "upload event");
            bank[b].phase = Ready;
            ++writes;
        } else {
            int b = reads % 2;
            require(s == stream && event == finished[b] && bank[b].phase == Consumed, "weight use event");
            bank[b].phase = Finished;
            ++reads;
        }
    };
    auto consume = [&](int i, int b, int first, int last) {
        require(i == reads && b == i % 2 && bank[b].owner == i && bank[b].phase == Active &&
                    first == r.wbuf + b * BANK && last == first + BANK - 1,
                "weight bank view");
        bank[b].phase = Consumed;
    };
#include "banks.inc"
    require(writes == 53 && reads == 53, "vision weight group count");
    cout << "COVER 53 upload and use intervals, 51 reuse fences\n";
}

static void packed_grid(int patches, int total) {
    constexpr int H = 6656, start = 7, gap = 1 << 26;
    const int height = 2, width = patches / 2;
    // The Rust command contains no padding bytes. Test that the worker
    // consumes the newline and leaves even a whitespace payload byte intact.
    string line = command(start, height, width, total);
    istringstream cin(line + "\n \n");
    string cmd;
    REQ(cin >> cmd && cmd == "vision");
#include "parse.inc"
    REQ(offset == start && h == height && w == width && cin.get() == ' ' && cin.get() == '\n');
    int n = h * w, cells = n / 4;
#include "counts.inc"
    require(packed == total && rows == (total <= 172 ? total : max(n, 172)) && linear_cells * 4 == rows,
            "linear shape");
    int r = 0, stream = 0, state = 0, delta = gap, index = 2 * gap, trig = 3 * gap;
    int q = 4 * gap, v = 5 * gap;
#include "peer.inc"
    require(k - q == rows * D && z - v == rows * D && 2 * rows * D <= gap, "padded peer overlap");
    int zeros = 0, normalized = 0;
    auto cudaMemsetAsync = [&](int at, int value, size_t bytes, int) {
        int begin = zeros ? q + n * D : z + n * 1176;
        int end = (zeros ? q : z) + rows * D;
        require(rows > n && value == 0 && at == begin && bytes == 2u * (end - begin), "zero tail");
        ++zeros;
    };
    auto angles = [&](int blocks, int, auto...) { require(blocks == n, "real spatial rows"); };
#include "tail.inc"

    struct {
        bool full;
    } groups[53]{};
    vector<int> windows{0, n};
    for (int i = 0; i < 53; i++) {
        groups[i].full = i % 2;
        int consumed = 0, active = 0, calls = 0;
        auto weight = [](int which) { return which; };
        auto dense = [&](int, int x, int id, int dst, int m, int out, int in, int bias = -1) {
            ++calls;
            if (i == 0) {
                require(x == z && dst == q && m == rows && out == D && in == 1176 && bias == -1,
                        "patch rows");
            } else if (i <= 50) {
                require(bias == id + 1 && m > 0 && m % 4 == 0, "biased linear shape");
                // A smaller row count is permissible only once a whole
                // FP32 partial exceeds the pinned workspace on both sides.
                require(m == total || (m <= total && size_t(m) * out * sizeof(float) > LT_BYTES),
                        "short bias shape");
                if (id <= 8) {
                    const int targets[] = {q, k, v, delta};
                    require(id == 2 * calls && m == rows && in == D && out == D && x == z &&
                                dst == targets[calls - 1],
                            "QKV and projection rows");
                } else if (id == 12) {
                    require(active == 0 && x == z + consumed * D && dst == q && in == D && out == M &&
                                m <= MLP_TILE && consumed + m <= rows && consumed < n,
                            "FC1 coverage");
                    active = m;
                } else {
                    require(id == 14 && m == active && x == q && dst == delta + consumed * D && in == M &&
                                out == D,
                            "FC2 coverage");
                    consumed += m;
                    active = 0;
                }
            } else {
                int expected = i == 51 && calls == 1 ? 6144 : 4096;
                require(x == q && dst == delta && bias == -1 && m == linear_cells && in == expected &&
                            out == (i == 51 ? 4096 : H),
                        "adapter rows");
            }
        };
        auto position = angles, layernorm = angles, rotate = angles, shuffle = angles;
        auto attend = [&](int, int a, int b, int c, int d, int length) {
            require(a == q && b == k && c == v && d == z && length == n, "padded attention");
        };
        auto add = [&](int blocks, int threads, int x, int y) {
            require(blocks * threads == n * D && x == state && y == delta, "padded residual");
        };
        auto gelu = [&](int blocks, int threads, int target, int input) {
            require(blocks * threads == (i == 51 ? linear_cells * 4096 : active * M) && target == q &&
                        input == (i == 51 ? delta : q),
                    "GELU shape");
        };
        auto normalize = [&](int, int input, int count, int cells_in_pack) {
            ++normalized;
            require(input == delta && count == n / 4 && cells_in_pack == total / 4, "RMS real rows");
        };
#include "schedule.inc"
        if (i > 0 && i <= 50)
            require(consumed == rows && active == 0, "MLP cover");
        else
            require(calls == (i == 51 ? 2 : 1), "projection count");
    }
    require(zeros == (rows > n ? 2 : 0), "tail initialization");
#include "result.inc"
    require(normalized == 1 && result == n / 4 * H, "returned feature count");
}
// Replay the Rust command stream. Keep the actual vector allocation,
// istream::read and H2D call; observe the copy at the device boundary.
static void binary_payloads(const char *path) {
    ifstream cin(path, ios::binary);
    int messages = 0;
    size_t bytes = 0;
    string cmd;
    while (cin >> cmd) {
        REQ(cmd == "vision");
#include "parse.inc"
        REQ(h > 0 && w > 0 && int64_t(h) * w <= MAXN);
        int n = h * w, z = 123;
        struct {
            int destination = -1;
            const B *source = nullptr;
            size_t count = 0;
            void h2d(int dst, const B *data, size_t length) {
                destination = dst;
                source = data;
                count = length;
            }
        } r;
#include "payload.inc"
        require(r.destination == z && r.source == patches.data() && r.count == 2352u * n &&
                    patches.size() == n * 1176u,
                "binary BF16 transfer");
        bool video = patches[0] != patches[588];
        for (size_t j = 0; j < patches.size(); ++j) {
            int x = int(j / 1176 % w * 14 + j % 14);
            bool second = video && (j / 588) % 2;
            require(patches[j] == ((x % 19 == offset) != second ? 0x3f80 : 0xbf80), "binary BF16 word");
        }
        ++messages;
        bytes += r.count;
        require(cin.peek() == 'v' || cin.eof(), "media message boundary");
    }
    require(messages == 274 && bytes == 48168960, "binary coverage");
    cout << "MATCH " << messages << " Rust/C++ payloads, " << bytes << " H2D bytes including maxima\n";
}
#undef CHECK
#undef REQ
#undef VTRACE

static void packed_cases() {
    int shapes = 0;
    require(LT_BYTES == 1048576 && FULL_ROWS == 172 && MLP_TILE == 2048 &&
                (FULL_ROWS - 4) * D * sizeof(float) <= LT_BYTES,
            "workspace threshold");
    for (int n = 4; n <= MAXN; n += 4) {
        for (int p = n; p <= max(n, 172); p += 4) {
            packed_grid(n, p);
            ++shapes;
        }
        // The SMT bound identifies the same row shape for all larger
        // packs. Exercise the largest legal wire value in addition.
        packed_grid(n, 4 * 1048576);
    }
    require(shapes == 4999, "packing domain");
    cout << "COVER " << shapes << " real/padded shape pairs, 53 groups, packed RPC through 4194304 patches\n";
}
