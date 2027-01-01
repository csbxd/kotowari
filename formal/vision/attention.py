"""Coder393 vision attention. Check the two Lt layouts at the matrix interface."""

import ast
import re
from types import SimpleNamespace as NS

import z3 as z
from upstream import View, check

N, D, HD, ROWS = 16384, 1536, 96, 256


def one(pattern, source):
    (result,) = re.findall(pattern, source)
    return result


def reference(model):
    # Execute the vision head layout and the final eager matmul on views.
    # RoPE preserves shape. The arithmetic checker verifies the probability cut.
    layer = NS(training=False, q_proj=lambda x: x, k_proj=lambda x: x, v_proj=lambda x: x)
    model.section(543, 546, self=layer, config=NS(hidden_size=D, num_attention_heads=16))
    check((layer.head_dim, layer.num_key_value_groups), (HD, 1), "native vision heads")
    # Compile the selected statements of the verified wheel once, then
    # replay every segment length. No tensor data or GPU libraries required.
    assignments = {s.lineno: s for s in ast.walk(model.tree) if isinstance(s, ast.Assign)}

    def statements(*lines):
        body = [assignments[i] for i in lines]
        return compile(ast.Module(body, []), model.filename, "exec")

    views = statements(566, 567, 568, 573, 574, 575)
    tail = statements(260, 261, 268, 269, 270, 622)
    repeat = model.function(238)

    def matmul(a, b):
        check((a, b), (p, value), "native PV operands")
        check((a.shape[-1], b.shape), (n, (1, 16, n, HD)), "native PV reduction shape")
        return View(*a.shape[:-1], b.shape[-1])

    def dropout(x, *, p, training):
        check((p, training), (0.0, False), "inference dropout")
        return x

    nn = NS(functional=NS(dropout=dropout))
    env = dict(self=layer, module=layer, repeat_kv=repeat, nn=nn, torch=NS(matmul=matmul), dropout=0.0)
    for n in range(4, N + 1, 4):
        state = dict(hidden_states=View(n, D), seq_length=n)
        exec(views, env, state)  # noqa: S102  statements of the pinned model
        key, value = state["key_states"], state["value_states"]
        for x in (state["query_states"], key, value):
            check(x.ops, (("view", (1, n, 16, HD)), ("permute", (0, 2, 1, 3))), "native input axes")
        p = View(1, 16, n, n)
        state.update(key=key, value=value, attn_weights=p)
        exec(tail, env, state)  # noqa: S102  statements of the pinned model
        check((state["key_states"], state["value_states"]), (key, value), "KV groups")
        check(
            state["attn_output"].ops,
            (
                ("permute", (0, 2, 1, 3)),
                ("contiguous", (1, n, 16, HD)),
                ("view", (n, D)),
                ("contiguous", (n, D)),
            ),
            "native PV output axes",
        )
    print("MATCH native PV input/output axes, 4096 key lengths and 16 heads")


def storage(root, vision):
    # Count BF16 words in existing allocations at the minimum supported chunk.
    engine = (root / "cuda/engine.cu").read_text()
    ops = (root / "cuda/ops.cuh").read_text()
    hidden, ff = map(int, one(r"constexpr int H = (\d+), F = (\d+),", ops))
    chunk = int(one(r"REQ\(chunk >= (\d+)\);", vision))
    for part in (
        "for (auto &b : peer) b = alloc<float>(chunk * H);",
        "p = alloc<float>(max(size_t(chunk) * 2 * F, head_scratch + max_rows * V));",
    ):
        check(" ".join(engine.split()).count(part), 1, "existing FP32 allocation")
    check((chunk, hidden, ff), (4096, 6656, 9984), "minimum vision allocation")
    check(vision.count("B *prob = (B *)r.p;"), 1, "in-place probability storage")
    check(vision.count("*v = (B *)r.peer[1], *z = v + rows * D;"), 1, "distinct V and output views")
    dense = int(one(r"constexpr int DENSE_KEYS = (\d+);", vision))
    check(dense, 3072, "dense crossover")
    check(int(one(r"constexpr int QUERY_TILE = (\d+);", vision)), ROWS, "query tile width")
    check(vision.count("B *q = (B *)r.peer[0], *k = q + rows * D,"), 1, "disjoint Q and K")
    check(16 * max(ROWS * N, dense**2) <= 2 * chunk * 2 * ff, True, "probability buffer")
    check(2 * N * D <= 2 * chunk * hidden, True, "V and output bounds")
    print("MATCH dense/tiled P reuse 288/128 MiB of p, disjoint Q/K and V/output views")


def reductions(root, vision):
    # The source check in verify.py binds the softmax and bsum bodies.
    # warpsum lives in the matrix codec and has its own loop here.
    src = vision.split("void softmax(", 1)[1].split("\n}", 1)[0]
    codec = (root / "cuda/codec.cuh").read_text()
    ops = (root / "cuda/ops.cuh").read_text()
    check(src.count("for (int j = 0; j < Items; j++)"), 3, "all load, sum and store items")
    check(src.count("sum += v[j];"), 1, "accumulate each FP32 numerator")
    check(src.count("sum = Threads == 32 ? warpsum(sum) : bsum(sum);"), 1, "1024-lane sum")
    check(src.count("B *p = scores + row * n;"), 1, "in-place softmax")
    # In a full block the second level has exactly one representative per warp.
    check("warp[lane / 32] = mx;" in src and "mx = warp[lane % (Threads / 32)];" in src, True, "max tree")
    check("w[threadIdx.x / 32] = x;" in ops and "w[threadIdx.x % 32] : 0;" in ops, True, "sum tree")
    starts = re.findall(
        r"for \(int k = (.*?); k; k /= 2\)\s+mx = fmaxf\(mx, __shfl_xor_sync\(0xffffffff, mx, k\)\);", src
    )
    check(starts, ["16", "Threads / 64"], "max XOR schedule")
    first = one(
        r"float warpsum\(float a\) \{\s*#pragma unroll\s*for \(int i = (\d+); i; i >>= 1\)\s*"
        r"a \+= __shfl_xor_sync\(0xffffffff, a, i\);\s*return a;\s*\}",
        codec,
    )
    # Track ordered lists, not sets. A missing or repeated input is an error.
    # The local sixteen leaves per lane are checked separately by softmax_indices.
    for name, start in (("sum", int(first)), ("max", int(starts[0]))):
        leaves = [[i] for i in range(1024)]
        for level in range(2):
            distance = start if level == 0 or name == "sum" else 1024 // 64
            while distance:
                leaves = [a + leaves[lane ^ distance] for lane, a in enumerate(leaves)]
                distance //= 2
            if level == 0:
                leaves = leaves[::32]
        for row in leaves:
            check(sorted(row), list(range(1024)), "vision attention " + name + " inputs")
    print("COVER long score and denominator trees, 1024 lane contributions per row")


def overlap(vision, integer, prove, mutant=None):
    # Form a producer relation for a global query. A repeated output is
    # owned by the last invocation. No equality of computed values is assumed.
    bound = one(r"for \(int next = 0; next < n; next \+= m\) \{\s+int j = (.*?);", vision)
    n, q, t = z.Ints("keys query cursor")

    def origin(cursor):
        return integer(bound, next=cursor, n=n, m=ROWS)

    def emits(cursor):
        return z.And(origin(cursor) <= q, q < origin(cursor) + ROWS)

    first = q / ROWS * ROWS
    final = (n - 1) / ROWS * ROWS
    last = z.If(q >= n - ROWS, final, first)
    repeated = z.And(n - ROWS <= q, q < final)
    prove(
        mutant or "final query tile anchored, exact overlap interval and last writer",
        z.And(3072 < n, n <= N, n % 4 == 0, 0 <= q, q < n, 0 <= t, t < n, t % ROWS == 0),
        z.And(
            0 <= origin(t), origin(t) <= t, origin(t) + ROWS <= n, origin(final) == n - ROWS,
            emits(t) == z.Or(t == first, t == last), (first != last) == repeated,
            0 <= first, first <= last, last < n, emits(first), emits(last),
            z.Implies(repeated, z.And(last == first + ROWS, origin(first) < origin(last))),
        ),
        bool(mutant),
    )


def addresses(vision, integer, prove, mutant=None):
    """Column-major Lt descriptors in BF16 words. Full P is metadata only."""
    n, start, q, k, d, h = z.Ints("keys start local_query key component head")
    env = dict(n=n, m=ROWS, D=D, HD=HD)
    layout = {
        name: tuple(integer(x, **env) for x in args.split(", "))
        for name, args in re.findall(r"(\w+) = matrix\((.*?)\);", vision)
    }
    constraints = []

    def at(name, row, col):
        rows, cols, ld, stride = layout[name]
        constraints.extend((0 <= row, row < rows, 0 <= col, col < cols))
        return h * stride + col * ld + row

    query = start + q
    equal = [
        at("value", d, k) == (k * 16 + h) * HD + d,
        at("full_prob", k, query) == (h * n + query) * n + k,
        at("prob", k, q) == (h * ROWS + q) * n + k,
        at("full_output", d, query) == (h * n + query) * HD + d,
        start * D + at("output", d, q) == (query * 16 + h) * HD + d,
    ]
    prove(
        mutant or "Lt full and tile addresses match native axes for every visible product",
        z.And(3072 < n, n <= N, n % 4 == 0, 0 <= start, start + ROWS <= n,
              0 <= h, h < 16, 0 <= q, q < ROWS, 0 <= k, k < n, 0 <= d, d < HD),
        z.simplify(z.And(*constraints, *equal), som=True),
        bool(mutant),
    )
    if mutant:
        return
    # Each address above is two nested uses of this row-major bijection.
    # The full shape can describe 2**32 words. Only individual strides
    # and indices into the physical tile have to fit in a signed int.
    a, b, x, y, outer, inner = z.Ints("a b x y outer inner")
    prove(
        "bounded and injective flattening for each Lt tensor axis",
        z.And(0 <= a, a < outer, 0 <= x, x < outer, 0 <= b, b < inner, 0 <= y, y < inner),
        z.And(0 <= a * inner + b, a * inner + b < outer * inner,
              (a * inner + b == x * inner + y) == z.And(a == x, b == y)),
    )
    check(max(N * N, 16 * ROWS * N, N * D) < 2**31, True, "Lt leading dimensions and offsets")


def workspace(root, vision, integer, prove, mutant=None):
    # wbuf offsets are BF16 words. Transfer and workspace sizes are bytes.
    ops = (root / "cuda/ops.cuh").read_text()
    engine = (root / "cuda/engine.cu").read_text()
    h = int(one(r"constexpr int H = (\d+)", ops))
    vocab = int(one(r", V = (\d+), RING =", ops))
    check(engine.count("wbuf = alloc<B>(size_t(V / 4) * H);"), 1, "wbuf capacity")
    check(engine.count("BL(cublasSetStream(handle, s));"), 1, "shared QK/PV stream")
    check(vision.count("REQ(size <= BANK);"), 1, "bank bound")
    words = z.simplify(integer(one(r", BANK = (.*?);", vision))).as_long()
    limit = 1 << int(one(r"constexpr size_t LT_BYTES = 1 << (\d+);", vision))
    check((words * 2, limit), (84 << 20, 1 << 20), "vision bank and workspace sizes")
    dense, tile = re.findall(r"r\.wbuf \+ ([^,;]+), (?:bytes|LT_BYTES),\s*r\.s\)", vision)
    bank, used, scratch = z.Ints("bank used_words scratch_bytes")
    upload, byte_count = one(
        r"cudaMemcpyAsync\(r.wbuf \+ (.*?), groups\[i\].host, (.*?), cudaMemcpyHostToDevice,", vision
    )
    base = 2 * integer(upload, b=bank, BANK=words)
    end = base + integer(byte_count.replace("groups[i].size", "used"), used=used)
    work = 2 * integer(tile, BANK=words)
    prove(
        mutant or "both asynchronous banks disjoint from dense and tiled Lt workspace",
        z.And(0 <= bank, bank < 2, 0 <= used, used <= words, 0 <= scratch, scratch <= limit),
        z.And(base == 2 * bank * words, end == base + 2 * used, end <= 2 * (bank + 1) * words,
              end <= work, work == 2 * integer(dense, BANK=words), work + scratch <= 2 * (vocab // 4) * h),
        bool(mutant),
    )


def verify(root, model, vision, integer, prove, mutations):
    reference(model)
    storage(root, vision)
    reductions(root, vision)
    overlap(vision, integer, prove)
    addresses(vision, integer, prove)
    workspace(root, vision, integer, prove)
    if not mutations:
        return
    overlap(vision.replace("min(next, n - m)", "min(next, n - m - 4)"), integer, prove, "lost final queries")
    addresses(vision.replace("matrix(HD, m, D, HD)", "matrix(HD, m, HD, HD)"),
              integer, prove, "Lt output interleaves wrong head")
    workspace(root, vision.replace("2 * BANK, LT_BYTES", "BANK, LT_BYTES"),
              integer, prove, "Lt workspace overwrites second weight bank")
