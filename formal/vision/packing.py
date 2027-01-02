"""Multi-image packing. Bind Rust, RPC, layer scheduling and token injection."""

import ast
import re
from hashlib import sha256
from types import SimpleNamespace as NS

import upstream
import z3 as z
from upstream import check

CAP = 1048576
H = 6656


def span(source, start, stop):
    i = source.index(start)
    return source[i : source.index(stop, i)]


def bind(root):
    slot, worker, engine = [
        (root / p).read_text() for p in ("src/slot.rs", "cuda/worker.cuh", "cuda/engine.cu")
    ]
    source = [
        span(slot, "const PATCH_BYTES:", "\n"),
        span(slot, "struct ImageKey {", "// Keep expanded token IDs"),
        span(slot, "        let mut end = 0;\n        let mut keys", "    fn shared(&self"),
        span(slot, "    async fn compare_stills(", "struct Worker {"),
        span(slot, "    async fn ack(", "    async fn begin("),
        span(slot, "self.input.write_all(format!", "            self.output.read_exact"),
        span(slot, "    async fn vision(", "    async fn sample("),
        span(slot, "        let mut staged = None;", "        let resume = self"),
        span(slot, "        let mut images = images\n", "            if save {"),
        span(worker, '        } else if (cmd == "vision")', '        } else if (cmd == "forward")'),
        span(worker, '        } else if (cmd == "features")', '        } else if (cmd == "memory")'),
        span(engine, "    void h2d(", "    void d2d("),
        span(engine, "struct Media {", "struct Layer {"),
        span(engine, "        for (auto &m : media) {", '        TRACE_PREFILL(write(r.s, r.id, -1, "embed"'),
    ]
    check(
        sha256("\n".join(source).encode()).hexdigest(),
        "71e731d62f07173833571a19d141346cf2a53f96c611cfe5c3a454e5f732c212",
        "review packed vision protocol",
    )
    return slot, worker, source[-1]


def command(slot):
    # Translate the two space-separated Rust format strings, including the
    # legacy short form. Feed each to the actual C++ extraction statements.
    short, long = re.findall(r'format!\("(vision .*?)"\)', slot)

    def render(template):
        return " + ".join(
            f"to_string({s[1:-1]})" if s.startswith("{") else f'string("{s}")'
            for s in re.split(r"(\{\w+\})", template)
            if s
        )

    return (
        "string command(int start, int h, int w, int packed) { "
        f"return packed == h * w ? {render(short)} : {render(long)}; }}\n"
    )


def snippets(vision, slot, worker):
    # Copy entire scheduling branches. Kernel calls receive the original
    # block/grid dimensions; fake base addresses are in BF16 elements.
    schedule = span(vision, "        if (!i) {\n            dense(", "        CHECK(cudaEventRecord(finished")
    schedule = schedule.replace("B *dest[]", "int dest[]")
    schedule = re.sub(r"(\w+)<<<(.*?), (\d+), 0, stream>>>\(", r"\1(\2, \3, ", schedule)
    (peer,) = re.findall(
        r"B \*q = \(B \*\)r.peer\[0\], \*k = (.*?), \*v = \(B \*\)r.peer\[1\], \*z = (.*?);", vision
    )
    (result,) = re.findall(r"vector<uint16_t> result\((.*?)\);", vision)
    return {
        "constants": "using B = uint16_t;\n"
        + span(vision, "constexpr int D =", "struct Group")
        + command(slot),
        "parse": span(worker, "int offset, h, w, packed", "// Images can be supplied"),
        "counts": span(vision, "if (!packed)", "// Pad only independent"),
        "tail": span(vision, "    if (rows > n)", "#ifdef KOTOWARI_TRACE").replace(
            "angles<<<n, 48, 0, stream>>>(trig, index, w)", "angles(n, 48, trig, index, w)"
        ),
        "peer": f"int k = {peer[0]}, z = {peer[1]};",
        "payload": span(vision, "vector<B> patches(", "auto stream = r.s;"),
        "schedule": schedule,
        "result": f"int result = {result};",
    }


def shapes(vision, slot, integer, prove):
    # Derive the two thresholds separately; compare to the independent
    # capacity test on the complete 1536-wide FP32 partial, rounded to
    # legal patch counts in multiples of four.
    (power,) = re.findall(r"constexpr size_t LT_BYTES = 1 << (\d+);", vision)
    (formula,) = re.findall(r"constexpr int FULL_ROWS = (.*?);", vision)
    (host_formula,) = re.findall(r"const FULL_ROWS: usize = (.*?);", slot)
    workspace = 1 << int(power)
    cuda = integer(formula.replace("sizeof(float)", "4"), LT_BYTES=workspace, D=1536)
    rust = integer(host_formula.replace("size_of::<f32>()", "4").replace("(1 << 20)", "1048576"))
    threshold = next(n for n in range(4, 16385, 4) if n * 1536 * 4 > 2**20)
    check(
        (workspace, z.simplify(cuda).as_long(), z.simplify(rust).as_long(), threshold),
        (1048576, 172, 172, 172),
        "workspace threshold",
    )
    check("constexpr size_t bytes = LT_BYTES;" in vision, True, "Lt preference width")
    check("rms<<<count, threads, 0, r.s>>>" in vision, True, "RMS grid")
    (row_expr,) = re.findall(r"int linear_rows\(int n, int packed\) \{\s+return (.*?);", vision)
    n, p = z.Ints("real_patches packed_patches")
    valid = z.And(n >= 4, n <= 16384, n % 4 == 0, p >= n, p <= 4 * CAP, p % 4 == 0)
    rows = integer(row_expr, n=n, packed=p, FULL_ROWS=cuda)
    # Rust .max(total.min(FULL_ROWS)) is checked by the slot digest.
    key = z.If(p < rust, p, rust)
    prove(
        "linear shape, Rust key and exhaustive shape representatives",
        valid,
        z.And(
            rows == z.If(n > key, n, key),
            rows >= n,
            rows <= 16384,
            rows % 4 == 0,
            rows == z.If(p <= threshold, p, z.If(n < threshold, threshold, n)),
            z.Or(rows == p, z.And(rows * 1536 * 4 > workspace, p * 1536 * 4 > workspace)),
        ),
    )
    before, after = z.Ints("occupied_prompt_rows last_image_end")
    prove(
        "packed count induction over disjoint image intervals",
        z.And(0 <= before, before <= after, after + n / 4 <= CAP, n > 0, n % 4 == 0),
        z.And(4 * before + n <= 4 * (after + n / 4), 4 * before + n <= 4 * CAP),
    )
    # Cell count selects a reduction width even when far more images are
    # present than one physical encoder call can hold.
    prove(
        "packed RMS schedule saturates before shape clipping",
        valid,
        z.If(p / 4 < 16, p / 4, 16) == z.If(rows / 4 < 16, rows / 4, 16),
    )


def injection(source, integer, prove, mutant=False):
    # Read both source and destination expressions in engine::step.
    ((first_expr, length_expr),) = re.findall(r"int first = (.*?\)), n = (.*?);", source)
    (at_expr,) = re.findall(r"int at = (.*?);", source)
    ((src_expr, size_expr),) = re.findall(
        r"m.rows.data\(\) \+ (.*?), size_t\((.*?)\) \* H \* sizeof\(B\)", source
    )
    start, cells, pos, t, token, j = z.Ints("image_start real_cells batch_start t token feature")
    valid = z.And(
        0 <= start,
        cells >= 1,
        cells <= 4096,
        start + cells <= CAP,
        0 <= pos,
        t >= 1,
        t <= 12288,
        pos + t <= CAP,
        0 <= token,
        token < CAP,
        0 <= j,
        j < H,
    )
    env = {"m.start": start, "cells": cells, "pos": pos, "t": t, "H": H}
    first = integer(first_expr, **env)
    length = integer(length_expr.replace("int(m.rows.size() / H)", "cells"), **env, first=first)
    at = integer(at_expr, **env, first=first)
    offset = integer(src_expr, **env, first=first)
    count = integer(size_expr, n=length)
    real = z.And(start <= token, token < start + cells, pos <= token, token < pos + t)
    within = (token - first) * H + j
    prove(
        "text x and feature offsets at arbitrary partial-image boundaries",
        valid,
        z.And(
            real == z.And(length > 0, first <= token, token < first + count),
            z.Implies(
                real,
                z.And(
                    offset + within == (token - start) * H + j,
                    at + within == (token - pos) * H + j,
                    at >= 0,
                    at + count * H <= t * H,
                    offset >= 0,
                    offset + count * H <= cells * H,
                    (offset + count * H) * 2 < 2**31,
                    (at + count * H) * 2 < 2**31,
                ),
            ),
        ),
        mutant,
    )


class Counts(tuple):
    """The length-vector operations used by the pinned multi-image helpers."""

    def __mul__(self, x):
        if isinstance(x, Counts):
            return Counts(a * b for a, b in zip(self, x, strict=True))
        return Counts(a * x for a in self)

    def __add__(self, x):
        return Counts(a + x for a in self)

    def __floordiv__(self, x):
        return Counts(a / x for a in self)

    def cumsum(self, dim, dtype=None):
        check(dim, 0, "pack axis")
        return Counts(sum(self[:i]) for i in range(1, len(self) + 1))

    def sum(self):
        return sum(self)

    def tolist(self):
        return list(self)


def hf_pack(trees, model, prove):
    # A T-group item and a second item after any earlier same-modality prefix.
    # Only the products h*w enter this interface. Factor 4*count as 2*(2*count).
    prefix, a, b, pixel, cut = z.Ints("previous_cells cells_a cells_b local_pixel window_end")
    frames, group = z.Ints("frames group_id")
    valid = z.And(
        prefix >= 0,
        1 <= frames,
        frames <= 300,
        0 <= group,
        group < frames,
        z.Or(frames == 1, a <= 256),
        1 <= a,
        a <= 4096,
        1 <= b,
        b <= 4096,
        prefix + frames * a + b <= CAP,
        0 <= pixel,
        pixel < 4 * a,
        0 < cut,
        cut <= 4 * a,
    )

    class Grid:
        def __init__(self, t, left, right):
            self.axes = (Counts([t, 1]), Counts([2, 2]), Counts([2 * left, 2 * right]))

        def __getitem__(self, key):
            return self.axes[key[1]]

        def prod(self, dim):
            check(dim, -1, "per-image product")
            return self[:, 0] * self[:, 1] * self[:, 2]

    def repeat(lengths, times):
        return Counts(x for x, n in zip(lengths, times, strict=True) for _ in range(n))

    def pad(values, widths, value):
        check((widths, value), ((1, 0), 0), "full intervals")
        return [value, *values]

    torch = NS(jit=NS(is_tracing=lambda: False), int32="i32", repeat_interleave=repeat)
    full = upstream.function(trees, "vision_utils.py", "get_vision_cu_seqlens", torch=torch, F=NS(pad=pad))
    # Symbolic per-group lengths, then execute all supported repeat counts.
    first, middle, last = full(Grid(1, a, b))
    for t in range(1, 301):
        check(full(Grid(t, 256, 1)), [1024 * i for i in range(t + 1)] + [1024 * t + 4], "HF full segments")
    model.globals["torch"].split = lambda features, sizes: sizes
    tower = NS(config=NS(vision_config=NS(merge_size=2)))
    parts = model.section(
        929, 930, self=tower, vision_outputs=NS(), image_grid_thw=Grid(frames, a, b), vision_features=None
    )
    left, right = parts.vision_outputs.pooler_output

    # Execute the window appends after stable sentinel removal. "cut" is
    # an arbitrary cumulative length up to the current image's last patch.
    stmts = [
        x for x in ast.walk(trees["vision_utils.py"]) if isinstance(x, ast.stmt) and 180 <= x.lineno <= 183
    ]
    stmts.sort(key=lambda x: x.lineno)
    check([x.lineno for x in stmts], [180, 181, 182, 183], "window append")
    prior = 4 * prefix
    base = 4 * a * group
    env = {
        "window_index_id": prior,
        "window_index": [],
        "index_new": base + pixel,
        "cu_window_seqlens": [prior],
        "seqlens": Counts([base, cut]),
        "spatial_merge_unit": 1,
        "grid_t": frames,
        "llm_grid_h": 2,
        "llm_grid_w": 2 * a,
    }
    exec(compile(ast.Module(stmts, []), "vision_utils.py", "exec"), env)  # noqa: S102  pinned wheel

    # For T>1 the native code broadcasts a per-group arange offset over
    # the 2x2 permutation. Select an arbitrary (group, pixel) of that sum.
    # For T=1 the offset is zero; the separate static check runs the skip.
    class Pick:
        def __init__(self, x):
            self.x = x

        def __mul__(self, y):
            return Pick(self.x * y)

        def __add__(self, other):
            return Pick(self.x + other.x)

        def view(self, t, d):
            check((t, d), (frames, 1), "temporal offsets")
            return self

        def unsqueeze(self, dim):
            check(dim, 0, "temporal broadcast")
            return self

        def reshape(self, dim):
            check(dim, -1, "temporal flatten")
            return self.x

    model.globals["torch"].arange = lambda t, device: Pick(group)
    expanded = model.section(
        794, 795, permutation=Pick(pixel), grid_thw=NS(device=None), frames=frames, height=2, width=2 * a
    )
    gather = model.section(
        796,
        797,
        indices=[],
        permutation=expanded.permutation,
        offset=prior,
        frames=frames,
        height=2,
        width=2 * a,
    )
    prove(
        "HF full/window intervals, temporal shuffle offsets and feature split",
        valid,
        z.And(
            first == 0,
            middle == 4 * a,
            last == 4 * (a + b),
            left == frames * a,
            right == b,
            env["window_index"][0] == prior + base + pixel,
            env["cu_window_seqlens"][-1] == prior + base + cut,
            env["window_index_id"] == prior + frames * middle,
            gather.indices[0] == prior + base + pixel,
            gather.offset == prior + frames * middle,
            (prior + base + pixel) / 4 == prefix + group * a + pixel / 4,
            prior + base + pixel < gather.offset,
            prior + frames * middle + 4 * b <= 4 * CAP,
        ),
    )
