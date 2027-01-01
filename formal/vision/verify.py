# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==4.15.4.0", "transformers==5.19.0"]
# ///
"""Coder393 image/video layout and selected BF16 boundaries. CPU only, C++17."""

import argparse
import ast
import os
import re
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import attention
import packing
import payload
import upstream
import video
import z3 as z
from upstream import check

# The visual expressions use the same primitive operations as the text proof.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fp"))
import arithmetic
import ieee
import oracle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def span(source, start, stop):
    i = source.index(start)
    return source[i : source.index(stop, i)]


def match(source, pattern):
    (result,) = re.findall(pattern, source)
    return result


def reviewed(media, vision, ops):
    # The digests are drift detectors, not evidence of semantic equality.
    check(
        sha256(vision.encode()).hexdigest(),
        "72deb7c42a2121541fde7eb22f4b314e38ac75ad81e4f9e0771d822e582bea86",
        "review vision.cuh",
    )
    check(
        sha256(span(media, "impl ImageInput {", "#[cfg(test)]").encode()).hexdigest(),
        "6a28a167e06e5c3ba1caa6ff4b7b0559ba6565fe5dddd3c8bdd71f12fed0afa1",
        "review patches()",
    )
    check(match(media, r"const PATCH: usize = (\d+);"), "14", "patch size")
    check(match(media, r"const MAX_TOKENS: usize = (\d+);"), "4096", "grid limit")
    helpers = ops[: ops.index("// MuseGlimmerText")] + span(
        ops, "__device__ __forceinline__ float bf(", "constexpr int ROW"
    )
    check(
        sha256(helpers.encode()).hexdigest(),
        "3ad0eab3d9911192e554f6e7972696a8c5bc5aea9fb81f2f07cf1fe74d372d9f",
        "review vision BF16 helpers",
    )


def layer_modes(model):
    # Read the Rust layer predicate and pin the in-order u8 flag writer.
    # Opposite patterns exercise both values at each zero-based layer index.
    assets = (ROOT / "src" / "assets.rs").read_text()
    manifest = (
        span(assets, "let vision = &root", "let draft = config(")
        + span(assets, "Ok(kinds.iter()", "#[derive(Deserialize)]")
        + span(assets, "    fn vision(", "    fn finish(")
    )
    check(
        sha256(manifest.encode()).hexdigest(),
        "8dc48b12ba8c4267b8992a14b397869bed7c759c7285810c69020756d437125f",
        "review vision.idx",
    )
    full = match(manifest, r'Ok\(kinds\.iter\(\)\.map\(\|v\| v == "(\w+)"\)\.collect\(\)\)')
    for flip in (0, 1):
        kinds = [("window_attention", "full_attention")[(i + flip) % 2] for i in range(50)]
        flags = [str(int(kind == full)) for kind in kinds]
        seen = []

        def block(x, *, position_embeddings, cu_seqlens, seen=seen):
            seen.append(cu_seqlens)
            return x

        tower = upstream.NS(layers=[block] * 50, config=upstream.NS(layer_types=kinds))
        model.section(
            866,
            875,
            self=tower,
            hidden_states=None,
            position_embeddings=None,
            cu_seqlens="1",
            cu_window_seqlens="0",
        )
        check(flags, seen, "vision.idx full flags")
    print("MATCH full/window flags at all 50 layer indices")


def host(tmp, source, cases, interpolation, error=None):
    # Keep production plan construction, guards, run call and destructor.
    # The host replaces device pointers with symbolic BF16 offsets.
    plan = span(source, "struct TiledPv {", "// Tile only the queries")
    plan = change(plan, "const B *v, const B *p, B *out", "int v, int p, int out")
    banks = span(source, "auto upload = [&](int i)", "        if (!i) {\n            dense(")
    banks += "        consume(i, b, weight(0), weight(1));\n"
    banks += span(source, "CHECK(cudaEventRecord(finished[b], stream))", "    vector<uint16_t> result(")
    constants = ("constexpr int DENSE_KEYS =", "constexpr int QUERY_TILE =")
    tiles = "\n".join(span(source, name, "\n") for name in constants)
    tiles += "\n" + span(source, "int m = n", "\n}")
    tiles, count = re.subn(
        r"(softmax<[^>]+>)<<<([^,]+), (\d+), 0, r\.s>>>\(prob, n(, packs)?\);",
        r"\1(\2, \3, active, launched, n\4);",
        tiles,
    )
    check(count, 4, "softmax launches")
    wy, wx = match(source, r"float weight = (.*) \* (.*);")
    snippets = {
        "coords": span(source, "float y = (row / w", "for (int j"),
        "axis": f"float reference = {interpolation};",
        "weight": f"float horizontal = {wx}, vertical = {wy};",
        "rms_threads": span(source, "int threads = 512;", "rms<<<"),
        "rms_load": span(source, "float acc[4] = {};", "float sum = acc"),
        **packing.snippets(source, *packing.bind(ROOT)[:2]),
        "order": span(source, "int n = h * w, cells", "// At chunk"),
        "dispatch": span(source, "if (groups[i].full)", "VTRACE(tensor"),
        "tiles": tiles,
        "tiled": plan,
        "banks": banks,
    }
    for label, code in snippets.items():
        (tmp / (label + ".inc")).write_text(code)
    binary = tmp / "layout"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-I",
            str(tmp),
            str(HERE / "layout.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    command = [str(binary)]
    if error is None and (tmp / "payload.bin").exists():
        command.append(str(tmp / "payload.bin"))
    run = subprocess.run(command, input=cases, text=True, capture_output=True, check=False)
    check((run.returncode, run.stderr.strip()), (1, error) if error else (0, ""), "layout")
    if not error:
        print(run.stdout.strip())


def integer(expr, **env):
    """Lower the small nonnegative-index expression language with exact division."""

    def read(node):
        if isinstance(node, (ast.Name, ast.Attribute)):
            value = env[ast.unparse(node)]
            return z.IntVal(value) if isinstance(value, int) else value
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return z.IntVal(node.value)
        if isinstance(node, ast.Call) and node.func.id in ("min", "max"):
            a, b = (read(n) for n in node.args)
            return z.If(a < b if node.func.id == "min" else a > b, a, b)
        if isinstance(node, ast.BinOp):
            a, b = read(node.left), read(node.right)
            op = {
                ast.Add: z.ArithRef.__add__,
                ast.Sub: z.ArithRef.__sub__,
                ast.Mult: z.ArithRef.__mul__,
                ast.Div: z.ArithRef.__truediv__,
                ast.Mod: z.ArithRef.__mod__,
            }
            return op[type(node.op)](a, b)
        raise ValueError(ast.dump(node))

    return read(ast.parse(expr, mode="eval").body)


def prove(name, domain, property_, mutant=False):
    s = z.Solver()
    s.set(timeout=15000)
    s.add(domain)
    check(s.check(), z.sat, name + " domain")
    s.add(z.Not(property_))
    result = s.check()
    if result != (z.sat if mutant else z.unsat):
        detail = s.model() if result == z.sat else s.reason_unknown()
        raise RuntimeError(f"{name}: {result} {detail}")
    print("DETECTED" if mutant else "UNSAT", name)


def patches(media, mutant=None):
    source = span(media, "let mut out = Vec::with_capacity(self.h", "Ok(out)")
    loops = re.findall(r"for (\w+) in 0\.\.([\w.]+)", source)
    # The closure appends a complete CHW patch. A second invocation reads
    # the next frame; still images and identical frames duplicate the suffix.
    before = source[: source.index("let start = out.len();")].count("for ")
    check(source.count("out.extend_from_within(start..);"), 1, "temporal copy")
    first, second = re.findall(r"\bappend\((.*?)\);", source)
    frame = {"&first": 0, "pixels": 1}
    distinct = z.Bool("distinct_frames")
    loops.insert(before, ("t", "2"))
    y, x, t, c, r, j, h, w = z.Ints("patch_y patch_x time channel row pixel h w")
    sizes = {"self.h": h, "self.w": w, "PATCH": 14, "3": 3, "2": 2}
    coords = {"y": y, "x": x, "t": t, "c": c, "r": r, "j": j}
    valid = z.And(
        h >= 2,
        w >= 2,
        h <= 8192,
        w <= 8192,
        0 <= y,
        y < h,
        0 <= x,
        x < w,
        0 <= r,
        r < 14,
        0 <= j,
        j < 14,
        0 <= c,
        c < 3,
        0 <= t,
        t < 2,
    )
    emitted = 0
    for name, length in loops:
        emitted = emitted * sizes[length] + coords[name]
    row = integer(match(source, r"let row = (.*);"), **coords, width=w * 14, PATCH=z.IntVal(14))
    address = integer(match(source, r"pixels\[(.*?)\]"), **coords, row=row)
    # View axes are checked in upstream.grids. Convert CHW coordinates back
    # to the interleaved RGB byte stream at the agreed resize boundary.
    src = 3 * (14 * w * (14 * y + r) + (14 * x + j)) + c
    dst = 1176 * (w * y + x) + 588 * t + 196 * c + 14 * r + j
    # The plane is an independent source label, not an assumption that
    # corresponding pixels in a pair of frames are equal.
    actual_plane = z.If(z.And(t == 1, distinct), frame[second], frame[first])
    native_plane = z.If(distinct, t, 0)
    prove(
        mutant or "Rust RGB addresses, distinct frame labels and temporal CHW patch offset",
        valid,
        z.simplify(z.And(src == address, dst == emitted, actual_plane == native_plane), som=True),
        bool(mutant),
    )
    k = z.Int("element")
    if not mutant:
        prove(
            "1176 components invert to two full CHW slices",
            z.And(k >= 0, k < 1176),
            z.And(
                k / 588 < 2,
                ((k / 196) % 3) * 196 + (k / 14 % 14) * 14 + k % 14 == k % 588,
            ),
        )


def shuffle(vision, mutant=False):
    # Use the bijection between even-grid coordinates and (cell, dy, dx).
    # The host independently checks window -> raster for every patch.
    source = span(vision, "__global__ void shuffle", "\n}")
    u, v, dy, dx, cols, j = z.Ints("cell_y cell_x dy dx cols j")
    valid = z.And(
        0 <= u,
        u < 4096,
        1 <= cols,
        cols <= 4096,
        0 <= v,
        v < cols,
        0 <= dy,
        dy < 2,
        0 <= dx,
        dx < 2,
        0 <= j,
        j < 1536,
    )
    coords = {"y": 2 * u + dy, "x": 2 * v + dx, "w": 2 * cols}
    cell = integer(match(source, r", cell = (.*);"), **coords)
    target, origin = match(source, r"out\[(.*)\] = z\[(.*)\];")
    check(origin, "blockIdx.x * D + j", "shuffle source")
    factors = [(coords["y"] / 2, u), (coords["w"] / 2, cols), (coords["x"] / 2, v)]
    if not mutant:
        prove("2x2 gather factors", valid, z.And(*(a == b for a, b in factors)))
        prove("cell index", valid, z.substitute(cell, *factors) == u * cols + v)
    base = z.Int("cell")
    address = integer(target, **coords, cell=base, D=z.IntVal(1536), j=j)
    expected = base * 6144 + 4 * j + 2 * dy + dx
    prove(
        "2x2 gather, channel-major shuffle and lane inverse",
        valid,
        z.And(
            address == expected,
            address % 4 == dy * 2 + dx,
            address / 4 % 1536 == j,
            address / 6144 == base,
        ),
        mutant,
    )


def softmax_indices(vision, mutant=False):
    # Pick any physical lane and loop iteration in the score row. Recover
    # both from the destination, including the cells masked by i >= n.
    bound = "__launch_bounds__(Threads == 1024 ? 1024 : 128) void softmax"
    src = span(vision, bound, "\n}")
    row, lane = match(src, r"int row = (.*?), lane = (.*?);")
    read, write = re.findall(r"int i = (.*?);", src)
    check(read, write, "score and probability address")
    block, tid, j = z.Ints("block thread item")
    check(match(vision, r"int packs = (\d+)\) \{"), "0", "default softmax grouping")
    packed, scalar = match(read, r"j / 4 < packs \? (.*) : (.*)")
    shapes = [(32, 128, n, 0) for n in (16, 32, 64)] + [(1024, 1024, 16, p) for p in (0, 2, 3, 4)]
    for threads, width, items, packs in shapes:
        if mutant and packs != 3:
            continue
        env = {"blockIdx.x": block, "threadIdx.x": tid, "blockDim.x": width, "Threads": threads}
        r = integer(row, **env)
        env.update(j=j, lane=integer(lane, **env))
        key = z.If(j / 4 < packs, integer(packed, **env), integer(scalar, **env))
        # Every packed group preserves its contiguous 4096-key interval.
        grouped = key < 4096 * packs
        flat = r * threads + z.If(grouped, key / 4 % threads, key % threads)
        item = z.If(grouped, key / 4096 * 4 + key % 4, key / threads)
        prove(
            "repeated softmax keys" if mutant else f"softmax {threads} lanes, {items} items, {packs} groups",
            z.And(0 <= block, block < 16 * 3072, 0 <= tid, tid < width, 0 <= j, j < items),
            z.And(
                r == block * (width // threads) + tid / threads,
                0 <= key, key < threads * items,
                flat / width == block, flat % width == tid, item == j,
                key == z.If(j < 4 * packs, j / 4 * 4096 + 4 * tid + j % 4, j * threads + tid % threads),
            ),
            mutant,
        )


def probability_mask(vision, mutant=None):
    src = span(vision, "void softmax(", "\n}")
    read = match(src, r"v\[j\] = i (<=?) n \? bf\(float\(p\[i\]\).*? : -INFINITY;")
    write = match(src, r"if \(i (<=?) n\)\s+p\[i\] = B\(v\[j\] / sum\);")
    n, key = z.Ints("n key")
    bound = {"<": key < n, "<=": key <= n}
    prove(
        mutant or "exact softmax read/write domain without padding",
        z.And(4 <= n, n <= 16384, n % 4 == 0, 0 <= key, key < 16384),
        z.And(bound[read] == (key < n), bound[write] == (key < n)),
        bool(mutant),
    )


def rope_indices(vision):
    # In one patch, all 768 pairs occupy distinct columns of the 16 heads.
    block, tid, j = z.Ints("block thread item")
    src = span(vision, "__global__ void rotate", "\n}")
    col, address = match(src, r"int j = (.*?), a = (.*?);")
    pair = tid + 256 * j
    column = integer(col, pair=pair)
    first = integer(address, **{"blockIdx.x": block, "D": 1536, "HD": 96, "pair": pair, "j": column})
    prove(
        "RoPE pair and head address",
        z.And(0 <= block, block < 16384, 0 <= tid, tid < 256, 0 <= j, j < 3),
        z.And(
            first / 1536 == block,
            (first + 48) / 1536 == block,
            first % 96 == column,
            column == pair % 48,
            first / 96 % 16 == pair / 48,
            (first + 48) / 96 == first / 96,
        ),
    )


def normalize(media, trees):
    mean, std = upstream.normalize(trees)
    sub, div = match(media, r"bf16::from_f32\(\(v as f32 - ([\d.]+)\) / ([\d.]+)\).to_le_bytes")
    # v and 127.5 are exact. Check each Rust FP32 operation against the
    # single exactly representable centered integer and the HF denominator.
    for byte in range(256):
        rust = (ieee.f(byte) - ieee.f(float(sub))) / ieee.f(float(div))
        native = ieee.f(2 * byte - int(2 * mean)) / ieee.f(2 * std)
        for cast in (lambda x: x, ieee.narrow):
            a, b = (z.simplify(z.fpToIEEEBV(cast(x))).as_long() for x in (rust, native))
            check(a, b, f"normalization byte {byte}")
    print("COVER 256 RGB values, FP32 and BF16 bits")


def change(src, old, new):
    check(src.count(old), 1, "mutation: " + old)
    return src.replace(old, new)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--mutations",
        action="store_true",
        help="exercise temporary faulty source variants",
    )
    cli.add_argument(
        "--rust",
        action="store_true",
        help="compile and check the frame sampler, renderer, staged payloads and vision RPC",
    )
    args = cli.parse_args()
    check(version("z3-solver"), "4.15.4.0", "solver")
    media, vision, ops = [
        (ROOT / path).read_text() for path in ("src/media.rs", "cuda/vision.cuh", "cuda/ops.cuh")
    ]
    reviewed(media, vision, ops)
    slot, worker, transfer = packing.bind(ROOT)
    packing.shapes(vision, slot, integer, prove)
    payload.wire_length(slot, vision, integer, prove)
    payload.staging(slot, integer, prove)
    shift = int(match(worker, r"row\[j\] = uint32_t\(x\[at \+ j\]\) << (\d+);"))
    bits = z.BitVec("feature_bits", 16)
    bf = z.fpBVToFP(bits, ieee.B)
    prove(
        "diagnostic RPC widens every finite BF16 feature exactly",
        z.And(z.Not(z.fpIsNaN(bf)), z.Not(z.fpIsInf(bf))),
        z.ZeroExt(16, bits) << shift == z.fpToIEEEBV(ieee.widen(bf)),
    )
    packing.injection(transfer, integer, prove)
    trees = upstream.wheel()
    model = oracle.Model(None)
    print("UPSTREAM Transformers 5.19.0", oracle.DIGEST)
    layer_modes(model)
    frames = video.bind(ROOT)
    video.dispatch(model)
    video.modalities(slot, prove)
    video.groups(trees, frames, prove)
    packing.hf_pack(trees, model, prove)
    video.interpolation(trees, prove)
    video.layouts(trees)
    normalize(media, trees)
    patches(media)
    shuffle(vision)
    softmax_indices(vision)
    probability_mask(vision)
    rope_indices(vision)
    attention.verify(ROOT, model, vision, integer, prove, args.mutations)
    arithmetic.run(model, vision, ops, args.mutations)
    interpolation = upstream.interpolation(trees, model)
    cases = upstream.grids(trees, model)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        if args.rust:
            video.sampler(trees, ROOT, tmp, frames)
            payload.rust(tmp, slot, media)
        host(tmp, vision, cases, interpolation)
        if args.mutations:
            check(vision.count("* 4 + j % 4 : j * Threads"), 2, "softmax load/store mutation sites")
            softmax_indices(vision.replace("* 4 + j % 4 : j * Threads", "* 4 : j * Threads"), True)
            probability_mask(
                change(vision, "i < n ? bf(float(p[i])", "i <= n ? bf(float(p[i])"), "read past score row"
            )
            probability_mask(
                change(vision, "if (i < n)\n            p[i]", "if (i <= n)\n            p[i]"),
                "write past score row",
            )
            payload.staging(change(slot, "*j == i)", "*j != i)"), integer, prove, "wrong staged index")
            renumbered = change(
                slot,
                ".enumerate()\n            .skip_while(|(_, im)| im.start + im.count() <= cached)",
                ".skip_while(|im| im.start + im.count() <= cached)\n            .enumerate()",
            )
            payload.staging(renumbered, integer, prove, "renumbered after skip")
            short = change(
                vision,
                "r.h2d(z, patches.data(), patches.size() * 2)",
                "r.h2d(z, patches.data(), patches.size())",
            )
            payload.wire_length(slot, short, integer, prove, "H2D count in words")
            payload.wire_length(
                slot,
                change(vision, "patches(n * 1176)", "patches(rows * 1176)"),
                integer,
                prove,
                "padded wire input",
            )
            bad_width = change(vision, "result.size() * sizeof(B)", "result.size() * sizeof(float)")
            try:
                reviewed(media, bad_width, ops)
            except ValueError as exc:
                if not str(exc).startswith("review vision.cuh"):
                    raise
                print("DETECTED source drift: returned feature width")
            else:
                raise RuntimeError("vision source drift guard inactive")
            for old, new, error in (
                (
                    "order.push_back(i * w + j)",
                    "order.push_back(j * h + i)",
                    "padded raster order",
                ),
                (
                    "attend(r, q, k, v, z, n);",
                    "attend(r, q, k, v, z, windows[1]);",
                    "attention domain",
                ),
                ("softmax<32, 16>", "softmax<32, 8>", "softmax coverage"),
                ("n <= 9 * 1024", "n < 9 * 1024", "softmax group"),
                ("n * 4 < 48 * 1024 - 128", "n * 4 <= 48 * 1024 - 128", "softmax group"),
                ("n <= DENSE_KEYS ? n", "n < DENSE_KEYS ? n", "QK domain"),
                ("min(next, n - m)", "next", "QK domain"),
                ("pv.run(r, v, prob, out + j * D)", "pv.run(r, v, prob, out + next * D)",
                 "overlap destination"),
                ("matrix(n, n, n, n * n)", "matrix(n, n, n, m * n)", "Lt reference descriptors"),
                ("matrix(HD, n, HD, n * HD)", "matrix(HD, n, D, HD)", "Lt reference descriptors"),
                ("matrix(n, m, n, n * m)", "matrix(n, m, n, n * n)", "Lt execution descriptors"),
                ("matrix(HD, m, D, HD)", "matrix(HD, m, HD, m * HD)", "Lt execution descriptors"),
                ("algo = result.algo;", "algo = {};", "Lt split query"),
                ("AlgoCheck(lt, op, value, prob", "AlgoCheck(lt, op, prob, value", "Lt execution descriptors"),
                ("v, value, p, prob", "v, prob, p, value", "Lt execution descriptors"),
                ("v, value, p, prob", "p, value, v, prob", "Lt source"),
                ("r.wbuf + 2 * BANK, LT_BYTES", "r.wbuf + BANK, LT_BYTES", "Lt workspace"),
                ("r.link, finished[b], 0", "r.link, finished[1 - b], 0", "wait for previous bank use"),
                ("stream, copied[b], 0", "stream, copied[1 - b], 0", "wait for weight upload"),
                ("32.f / h - .5f", "32.f / w - .5f", "half-pixel coordinates"),
                ("max(n, min(packed, FULL_ROWS))", "n", "linear shape"),
                ("min(MLP_TILE, remaining - MLP_TILE / 2)", "MLP_TILE", "short bias shape"),
                ("z + n * 1176", "z + n * D", "zero tail"),
                ("normalize(r, delta, cells,", "normalize(r, delta, linear_cells,", "RMS real rows"),
                ("result(cells * H)", "result(linear_cells * H)", "returned feature count"),
            ):
                host(tmp, change(vision, old, new), cases, interpolation, error)
                print("DETECTED", error)
            packing.injection(
                change(transfer, "(first - pos) * H", "(first - pos + 1) * H"), integer, prove, True
            )
            patches(change(media, "row + j * 3 + c", "row + j + c"), "RGB stride")
            video.modalities(
                change(
                    slot,
                    "prefix.packed[usize::from(key.video)]",
                    "prefix.packed[usize::from(!key.video)]",
                ),
                prove,
                True,
            )
            video.groups(trees, change(frames, "pair.get(1)", "pair.get(0)"), prove, True)
            patches(change(media, "append(pixels);", "append(&first);"), "duplicated second video frame")
            shuffle(change(vision, "(y % 2) * 2 + x % 2", "(x % 2) * 2 + y % 2"), True)


if __name__ == "__main__":
    main()
