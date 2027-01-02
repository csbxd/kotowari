"""Bind the KV model to the reviewed CUDA code, without running the engine."""

import os
import re
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUDA = ROOT / "cuda"


def fragment(src, start, stop):
    if src.count(start) != 1:
        raise ValueError(f"missing or ambiguous fragment {start!r}")
    i = src.index(start)
    return src[i : src.index(stop, i)]


def numbers(src, pattern):
    (result,) = re.findall(pattern, src)
    return tuple(map(int, result)) if isinstance(result, tuple) else int(result)


engine = (CUDA / "engine.cu").read_text()
ops = (CUDA / "ops.cuh").read_text()
draft = (CUDA / "draft_ops.cuh").read_text()
native = (CUDA / "native_attention.cuh").read_text()
prefill = (CUDA / "native_prefill.cuh").read_text()
long_kernel = (CUDA / "native_long.cuh").read_text()
SWA_PAD = numbers(native, r"if \(local && !narrow && n == (\d+) && skip \+ ld <= past \+ t\)")
SM_ALIGN = numbers(prefill, r"__align__\((\d+)\) unsigned short sm")
STORE_MASK = numbers(prefill, r"col \^ \(\(r & (\d+)\) \* lanes\)")
LOAD_MASK, LOAD_SHIFT = numbers(long_kernel, r"s \^= \(lane & (\d+)u\) << (\d+);")
SUM_BIAS = numbers(long_kernel, r"int segment = gridDim.y - (\d+) - blockIdx.y;")
PREFILL_WIDE_MIN, PREFILL_WIDE_START, PREFILL_MIN, PREFILL_START = numbers(
    native, r"if \(!local && \(\(t >= (\d+) && past >= (\d+)\) \|\| \(t >= (\d+) && past >= (\d+)\)\)\)"
)
TILE_LIMIT, TILE_NEAR, TILE_FAR = numbers(native, r"int tile = past \+ t <= (\d+) \? (\d+) : (\d+);")
STAT_ROWS, STAT_STEP, VALUE_ROWS, VALUE_STEP = numbers(
    prefill, r"int StatsRows = (\d+), StatsStep = (\d+), ValueRows = (\d+), ValueStep = (\d+);"
)
VALUE_LIMIT, VALUE_FAR_ROWS, VALUE_FAR_STEP = numbers(
    prefill,
    r"if \(segments <= (\d+)\)\s*dispatch<Output, ValueRows, ValueStep>\([^;]+;\s*"
    r"else\s*dispatch<Output, (\d+), (\d+)>\(",
)
CHUNK, CAP = numbers(engine, r"REQ\(chunk >= 128 && chunk <= (\d+) && cap > 0 && cap <= (\d+)\);")
H, F, A, G, V, RING = numbers(
    ops, r"int H = (\d+), F = (\d+), A = (\d+), G = (\d+), V = (\d+), RING = (\d+);"
)
DK, DC, DW = numbers(draft, r"DK = (\d+), DC = (\d+), DW = (\d+);")
LONG = numbers(native, r"if \(!batch.local && batch.past >= (\d+)\)")
HISTORY = numbers(engine, r"int past = local \? min\((\d+), pos\) : pos;")
HEADS, DIM, WIDTH = numbers(native, r"int heads = (\d+), dim = (\d+), window = (\d+);")
STRIPE, THREADS, LANES = numbers(native, r"int stripe = (\d+), threads = (\d+), lanes = (\d+);")
SCORES = numbers(native, r"score_capacity = (\d+) << 20;") << 20
WORKSPACE = numbers(native, r"workspace_bytes = (\d+) << 20;") << 20


slot = (ROOT / "src/slot.rs").read_text()
vision = (CUDA / "vision.cuh").read_text()
slot_prefill = fragment(slot, 'let cache = params["cache_prompt"]', "Ok(Timing {")
PACKED_GROUPS = numbers(slot, r"let mut packed = \[0usize; (\d+)\];")
PACKED_BEFORE_SKIP = slot_prefill.index("Prefix::new(prompt,") < slot_prefill.index(".skip_while(")
MEDIA_KIND = "video: bool," in fragment(slot, "struct ImageKey {", "\n}")
LAYOUT_FIELDS = re.findall(r"self\.(\w+) == other\.\1", fragment(slot, "fn same_layout(", "\n    }"))
PATCH_SIZE, PATCH_ELEMENT_BYTES = numbers(slot, r"const PATCH_BYTES: usize = (\d+) \* (\d+);")
ORIGINAL_INDEX = slot_prefill.index(".enumerate()") < slot_prefill.index(".skip_while(")
HOST_BITS, HOST_DIM = numbers(
    slot, r"const FULL_ROWS: usize = 4 \* \(\(1 << (\d+)\) / \(4 \* (\d+) \* size_of::<f32>\(\)\) \+ 1\);"
)
VISION_BITS = numbers(vision, r"constexpr size_t LT_BYTES = 1 << (\d+);")
VISION_DIM = numbers(vision, r"constexpr int D = (\d+),")
VISION_DENSE = numbers(vision, r"constexpr int DENSE_KEYS = (\d+);")
VISION_TILE = numbers(vision, r"constexpr int QUERY_TILE = (\d+);")
NORM_CELLS = numbers(vision, r"rows <= min\(cells, (\d+)\)")
HOST_FULL = 4 * ((1 << HOST_BITS) // (4 * HOST_DIM * 4) + 1)
VISION_FULL = 4 * ((1 << VISION_BITS) // (4 * VISION_DIM * 4) + 1)


def reviewed(label, expected, *sections):
    digest = sha256("\n".join(sections).encode()).hexdigest()
    if digest != expected:
        raise ValueError(f"review {label} against the KV model before accepting source changes ({digest})")


def check_packed_loads(source):
    # Bind the inverse-address lemma to all three actual ldmatrix sites.
    loads = re.findall(r"load16<([^>]+)>\(([^;]+)\);", source)
    if loads != [
        ("false, true", "sm + warp * heads * dim + d * 16, dim"),
        ("false, true", "buf + t * 16 * dim + d * 16, dim"),
        ("true, true", "buf + (Step + t * 16) * dim + j * 16, dim"),
    ]:
        raise ValueError("review packed Q/K/V load sites")


def long_shape(tile):
    """Extract the launch and warp geometry used by score_tile and value_tile."""

    def read(pattern):
        return numbers(long_kernel, pattern)

    one, single, multi = read(r"int block = Rows == (\d+) \? (\d+) : (\d+);")
    wide, large, small = read(r"int keys = Rows == (\d+) \? (\d+) : (\d+);")
    qstep = read(r"int step = (\d+);")
    lo, wy_lo, hi, wy_hi, wy_mid = read(
        r"int wy = Rows == (\d+) \? (\d+) : Rows == (\d+) \? (\d+) : (\d+),"
    )
    base, reduced = read(r"int pv_rows = Rows == (\d+) \? (\d+) : Rows;")
    limit, wide_step, narrow_step = read(r"int pv_step = Rows == (\d+) \? (\d+) : (\d+);")
    wc = read(r"int wc = (\d+);")
    bound, my_lo, my_hi = read(r"int my = Rows <= (\d+) \? (\d+) : (\d+),")
    rows = reduced if tile == base else tile
    return (
        single if tile == one else multi,
        large if tile == wide else small,
        qstep,
        wy_lo if tile == lo else wy_hi if tile == hi else wy_mid,
        rows,
        wide_step if tile == limit else narrow_step,
        wc,
        my_lo if rows <= bound else my_hi,
    )


def check_long_loads(source):
    # The shared byte-address proof must apply to both arrays of each MMA.
    if (
        re.findall(r"bool packed = (\w+) != (\d+);", source) != [("Rows", "128"), ("Tile", "128")]
        or re.findall(r"__align__\((\d+)\)", source) != [str(SM_ALIGN)] * 2
        or re.findall(r"int dst = packed \? col \^ \(\(r & (\d+)\) \* lanes\) : col;", source)
        != [str(STORE_MASK)] * 3
        or re.findall(r"load16<(\w+), packed>", source) != ["false", "false", "false", "true"]
    ):
        raise ValueError("review long Q/K/P/V layout")
    if (
        "int key = segment * stripe + (i * threads + threadIdx.x) * lanes;" not in source
        or "part[row * gridDim.y + segment] = sum;" not in source
    ):
        raise ValueError("review long denominator stripe addressing")


def verify_engine(source):
    reviewed(
        "KV allocation, copies and attention dispatch",
        "9735c9e828456a97330b793d3d77d2e0dcf49ea23b4ee071c01dfd67341bbded",
        fragment(source, "void d2d(", "int errors()"),
        fragment(source, "wbuf = alloc<B>(", "CHECK(cudaHostAlloc(&staging"),
        fragment(source, "a = alloc<B>(size_t(chunk) * F);", "CHECK(cudaHostAlloc(&cpu"),
        fragment(source, "void mlp(", "void finish("),
        fragment(source, "void ring(", "void mlp("),
        fragment(source, "vector<int> step(", "for (int i = 0; i < t; i++)"),
        fragment(ops, "using B =", "RING ="),
        fragment(ops, "__global__ void preparekv(", "template <bool MLP>"),
    )
    reviewed(
        "vision scratch and BF16 media transfer",
        "2feb32f7cd6a6d17f344295904ab2433f4aa7b8deeafdb8cb5c3f2cc08a4049d",
        fragment(source, "struct Media {", "vector<Media> media;"),
        fragment(source, "for (auto &m : media)", 'TRACE_PREFILL(write(r.s, r.id, -1, "embed"'),
        fragment(vision, "constexpr int D =", "struct Group"),
        fragment(vision, "void normalize(", "// ATen dispatches"),
        fragment(vision, "constexpr int QUERY_TILE =", "#ifdef KOTOWARI_TRACE"),
        fragment(vision, "vector<uint16_t> encode(", "    vector<int> order, windows;"),
        fragment(vision, "    REQ(chunk >= 4096);", "    angles<<<"),
        fragment(vision, "            shuffle<<<", "    return result;"),
    )


def prefill_events():
    # The positions model cancellation at statement boundaries in one
    # prefill iteration. Interrupted worker RPCs need a fresh worker.
    region = slot_prefill
    stops = [0, *(m.start() for m in re.finditer(re.escape("check(cancelled)?;"), region)), len(region)]
    return stops, tuple(
        region.index(label)
        for label in (
            ".compare_stills(",
            "prefix.shared(old)",
            ".rfind(",
            'format!("drop {at}")',
            "self.checkpoints.remove(i)",
            "self.prefix.insert(prefix)",
            ".begin(prefix.variant, params, resume.then_some(cached))",
            'format!("save {n}")',
            "self.checkpoints.push(n)",
            'format!("restore {cached}")',
            ".skip_while(",
            "staged.take_if(",
            "self.worker.vision(",
            ".forward(pos,",
            'format!("save {end}")',
            "self.checkpoints.push(end)",
        )
    )


def check_probe_scope(source):
    # Only the local comparison may pass Some(position). Recheck the
    # strict entry point before selecting the worker's restore position.
    prefill = fragment(source, 'let cache = params["cache_prompt"]', "Ok(Timing {")
    calls = re.findall(r"\.shared_bound\((.*)\)", source.split("struct Worker {")[0])
    if calls != ["other, None", "old, Some(im.start)"] or ".shared_bound(" in prefill:
        raise ValueError("probe used outside the still comparison")
    if not (
        prefill.index(".compare_stills(") < prefill.index("prefix.shared(old)") < prefill.index(".rfind(")
    ):
        raise ValueError("restore did not use a fresh strict prefix comparison")


def worker_kv():
    # Include the live cursor and the committed logit row used by resume.
    # Diagnostic score requests and sampling internals are checked separately.
    worker = (CUDA / "worker.cuh").read_text()
    yield fragment(worker, "struct Checkpoint {", "int worker()")
    yield fragment(worker, "    int variant = 0,", "\n")
    for guard in (
        'cmd == "begin"',
        'cmd == "resume"',
        'cmd == "vision"',
        'cmd == "forward"',
        'cmd == "save" || cmd == "restore" || cmd == "drop"',
        'cmd == "next"',
    ):
        yield fragment(worker, f"if ({guard}) {{", "\n        } else")


def verify_sources():
    if (CHUNK, CAP, RING, DK, DW, HISTORY) != (12288, 1048576, 2064, 512, 16, 2047):
        raise ValueError("review cache shape or position bounds")
    verify_engine(engine)
    check_long_loads(long_kernel)
    try:
        check_long_loads(long_kernel.replace("+ segment] = sum;", "+ blockIdx.y] = sum;"))
    except ValueError:
        print("source guard rejected reversed denominator storage")
    else:
        raise RuntimeError("undetected reversed denominator storage")
    check_packed_loads(prefill)
    try:
        check_packed_loads(prefill.replace("load16<false, true>(sm", "load16<false, false>(sm"))
    except ValueError:
        print("source guard rejected unpacked Q load")
    else:
        raise RuntimeError("undetected unpacked Q load")
    try:
        verify_engine(engine.replace("at = offset % RING", "at = (offset + 1) % RING"))
    except ValueError:
        print("source guard rejected shifted ring offset")
    else:
        raise RuntimeError("undetected ring offset mutation")
    check_probe_scope(slot)
    try:
        check_probe_scope(slot.replace("prefix.shared(old)", "prefix.shared_bound(old, Some(0))"))
    except ValueError:
        print("source guard rejected probe-based restore")
    else:
        raise RuntimeError("undetected probe-based restore")
    media = (ROOT / "src/media.rs").read_text()
    video = (ROOT / "src/media/video.rs").read_text()
    reviewed(
        "media cache identity",
        "18ac25fa801440c427c766b3ad05495b4cc4cb20fbe98a2bc4fac21f7e321020",
        fragment(slot, "const PATCH_BYTES:", "\n"),
        fragment(media, "const PATCH:", "\n"),
        fragment(media, "let lut: [[u8; 2]; 256]", "        Ok(out)"),
        fragment(media, "Ok(ImageInput {", "\n    })"),
        fragment(media, "pub fn count(&self)", "\n    }"),
        fragment(video, "let second = pair.get(1)", "\n"),
        fragment(video, "let digest = Sha256::new()", "\n        });"),
    )
    reviewed(
        "cold tiles, prefix identity, live decode and branch selection",
        "4ed103f0fe5a5e0e2a211883cc7d5c3b885d3d3e34c6f4d465e670d1ef247054",
        fragment(slot, "fn new(ids:", "struct Worker"),
        fragment(slot, "async fn begin(", "async fn forward("),
        fragment(slot, "async fn vision(", "\n    }"),
        slot_prefill,
        fragment(slot, "pub async fn generate(", "\n}\n"),
        fragment(
            (ROOT / "src/assets.rs").read_text(),
            'let text = &root["text_config"];',
            'let vision = &root["vision_config"];',
        ),
    )
    reviewed(
        "target attention indexing",
        "2eb81d91e30a3dc6d10cc556f9b20947e2a8e1fe9285eb557782ff3b8de884c0",
        fragment(native, "constexpr int heads", "__device__ __forceinline__ float scaled"),
        native[native.index("__host__ __device__ constexpr int ceildiv") :],
        long_kernel,
        prefill,
    )
    # A change of weight family is allowed at begin only with zero
    # checkpoints. The conversion borrows the input and scratch buffers
    # after both streams drain. No old KV prefix or cached score remains eligible.
    reviewed(
        "weight switch at begin",
        "34b623018e543246d0a08fd1d96251d76e4cc84f23a5b354d3f2273a351281cc",
        (CUDA / "delta.cuh").read_text(),
    )
    reviewed(
        "window snapshots, replay, worker",
        "931713c46719bf82f473f739c682fa207141b37991fda158a85563d42763fc24",
        fragment(engine, "void transfer_window(", '#include "vision.cuh"'),
        fragment(engine, "bool branch =", "vector<int> ids(n);"),
        fragment(engine, "int t = min<long>(", "if (top.size())"),
        *worker_kv(),
    )
    reviewed(
        "DFlash cache, taps, attention",
        "8b15e14ad4600f56613d4d59720d0b675769ca600853174d0d419e48c5eafc91",
        draft,
        (CUDA / "draft_rank.cuh").read_text(),
        fragment((CUDA / "draft.cuh").read_text(), "void commit_taps(", "for (int j = 0; j < t - 1; j++)"),
        fragment(engine, "if (ff && record_features", 'if (getenv("TRACE"))'),
        (CUDA / "attention.cu").read_text(),
        (ROOT / "scripts/prepare_cuda.sh").read_text(),
    )
    # Offline model runs bind the build recipe's upstream revision. When
    # local FlashAttention sources are available, check the actual headers too.
    fa = ROOT / os.environ.get("FA_DIR", "fa")
    if fa.exists() or "FA_DIR" in os.environ:
        src = fa / "csrc/flash_attn/src"
        reviewed(
            "FlashAttention mask",
            "9535e22148088678e107781bf8d174cf674a557152ff029acc2d912afc7ece2b",
            (src / "mask.h").read_text(),
        )
        reviewed(
            "FlashAttention forward",
            "31d5aeb6cf52bd5173ca2c41059f2c536fa4928708ef84585e3d5de06f201d50",
            (src / "flash_fwd_kernel.h").read_text(),
        )
    else:
        print("DFlash assumes the pinned FlashAttention headers (no local checkout)")
