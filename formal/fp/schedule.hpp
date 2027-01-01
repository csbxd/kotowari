// Trace the production Rank launch sequence after erasing launch configuration
// and instrumentation. Kernels are opaque at this level. Their scalar semantics
// are checked separately by trace.cpp.
namespace dispatch {
using std::min;
constexpr int DW = 16;
struct Layer {
    int k = 40, v = 41;
    string gains[4], *norm[4], qg, o, up, down;
};
struct Rank {
    Layer L[52];
    string head[4], final = "final", *finalw = &final;
    int control, counter = 0;
    enum {
        x = 1,
        hidden,
        input,
        bad,
        sk = 10,
        sv,
        q,
        p,
        a,
        partial,
        wbuf,
        handle,
        s,
        directions = 0,
        scores = 200,
        id = 0
    };
    int peer[2] = {0, 1};
    void note(string op) { emit(to_string(counter++), Expr(op)); }
    static void check(bool yes) {
        if (!yes)
            throw std::runtime_error("unknown operand in engine schedule");
    }
    static void h2d(int dst, int src, int) { check(dst == hidden && src == input); }
    static void ring(int, int, int, int, bool) {}
    void mat(string w, int in, int dst, int, int = 0, float * = nullptr) {
        bool output = w[0] == 'o' || w[0] == 'd';
        if (w[0] == 'h')
            check(in == hidden && (dst == p || dst >= scores));
        else
            check(output ? in == a && dst == partial : in == hidden && dst == p);
        note(w);
    }
    template <bool Emb> void norm(int in, int out, int embedding, string *gain, int) {
        check(Emb && in == x && out == hidden && embedding == hidden);
        note("embed");
        note(*gain);
    }
    template <bool Emb> void norm(int in, int out, std::nullptr_t, string *gain, int) {
        check(!Emb && in == x && out == hidden);
        note(*gain);
    }
    void preparekv(int proj, int query, int k, int v, int, bool local) {
        check(proj == p && query == q && k == (local ? sk : 40) && v == (local ? sv : 41));
        note(local ? "rope" : "nope");
    }
    void native_attention(int, int query, int k, int v, int out, int, int, int, bool local, int) {
        check(query == q && k == (local ? sk : 40) && v == (local ? sv : 41) && out == a);
        note(local ? "local" : "global");
    }
    template <bool Mlp> void activation(int proj, int out, int) {
        check(proj == p && out == a);
        note(Mlp ? "silu" : "gate");
    }
    void residual(int skip, int left, int right, string *post, string *pre, int dest, int) {
        check(skip == x && left == partial && dest == hidden);
        note(*post);
        note("add" + to_string(right));
        if (pre)
            note(*pre);
    }
    void project(int skip, int direction, int scale, string *pre, int dest, int) {
        check(skip == x && scale == control && dest == hidden);
        note("sp" + to_string(direction));
        if (pre)
            note(*pre);
    }
    void logits(int accum, int, int) {
        check(accum == scores);
        note("softcap");
    }
#define TRACE_PREFILL(...) ((void)0)
#define CHECK(...) ((void)0)
#include "engine.inc"
#undef CHECK
#undef TRACE_PREFILL
    void run(int strength, int rows) {
        stage = "schedule" + to_string(strength) + "_" + to_string(rows);
        control = strength;
        for (int i = 0; i < 52; ++i) {
            auto &z = L[i];
            string index = to_string(i);
            z.qg = "qg" + index;
            z.o = "o" + index;
            z.up = "up" + index;
            z.down = "down" + index;
            for (int j = 0; j < 4; ++j) {
                z.gains[j] = "norm" + index + "_" + to_string(j);
                z.norm[j] = &z.gains[j];
            }
        }
        for (int j = 0; j < 4; ++j)
            head[j] = "head" + to_string(j);
        start(rows);
        for (int i = 0; i < 52; ++i)
            for (int ff = 0; ff < 2; ++ff) {
                if (ff)
                    mlp(i, rows, nullptr);
                else
                    attn(i, 0, rows, nullptr);
                finish(i, ff, rows);
            }
        last(rows, rows);
    }
};
} // namespace dispatch
