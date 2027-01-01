"""Score-free long prefill obligations in addition to the shared MMA map."""

import re
from hashlib import sha256
from itertools import product

import ieee
import z3 as z
from oracle import scalar

# The PTX fragment interpretation is shared with fused.py. This additional
# digest binds the reviewed warp loops, member ordering, and launch sequence.
DIGEST = "36e6d57f6b65cd35305d87892a2262c843715aa16ea65df7e5489b78b78f6525"


def bind(source, long_path, folder, extract):
    if sha256(source.encode()).hexdigest() != DIGEST:
        raise ValueError("review cuda/native_prefill.cuh against the score-free arithmetic proof")
    slices = {
        "stats": r"for \(int i = 0; i < 2; \+\+i\) \{\n        int h = .*?\n    }",
        "mask": r"if \(!Full && key \+ Step > valid_end\) \{.*?\n        }",
        "lane": r"for \(int j = 0; j < 4; \+\+j\) \{\n                int i = j % 2;.*?\n            }",
        "scale": r"x = scaled\(B\(x\)\);",
        "panel": r"template <int Rows, int Keys, bool Values,.*?\n}",
        "q_load": r"query\[d\] = load16<[^;]+;",
        "k_load": r"Matrix16 b = load16<[^;]+?\(buf \+ t \*[^;]+;",
        "v_load": r"Matrix16 b = load16<[^;]+?\(buf \+ \(Step[^;]+;",
        "q_stage": r"panel<Rows, Rows, [^;]+;",
        "kv_stage": r"panel<Rows, Step, [^;]+?\(sm, k,[^;]+;",
        "prefetch": r"panel<Rows, Step, [^;]+?\(sm \+ [^;]+;",
        "cur": r"int cur = [^;]+;",
        "buffer": r"auto \*buf = [^;]+;",
    }
    for name, pattern in slices.items():
        (folder / f"replay_{name}.inc").write_text(extract(source, pattern))
    # Keep the production dispatch condition, dimensions and call order.
    # Only the CUDA launch brackets of the three merges are removed.
    run = extract(source, r"inline void run\(.*?\n}")
    run, count = re.subn(r"<<<.*?>>>", "", run)
    if count != 3:
        raise ValueError("unexpected prefill merge sequence")
    (folder / "replay_run.inc").write_text(run)
    (folder / "replay_address.inc").write_text(
        extract(
            long_path,
            r"unsigned lane = threadIdx.x % 32;\n    unsigned s = __cvta_generic_to_shared.*?s \^= [^;]+;",
        )
    )


def expected(facts):
    # Reuse only terms derived from the pinned upstream eager implementation.
    cuts = {
        name: term
        for key in facts
        if key.startswith("attn.")
        for name, term in [key.removeprefix("attn.").split(" ")]
    }
    for end in range(65):
        for h, k in product(range(16), range(64)):
            raw = f"d{h}_{k}" if k < end else scalar(float("-inf"))
            for name, dest in (("score", f"peak{h}"), ("weight", f"denom{h}"), ("p", f"p{h}_{k}")):
                expr = (
                    cuts[name].replace("dot", raw).replace("peak", f"peak{h}").replace("denom", f"denom{h}")
                )
                facts[f"replay{end}.{dest} {expr}"] += 1
                if end == 64:
                    facts[f"full.{dest} {expr}"] += 1
                if name == "p":
                    # The far PV path recomputes the same probabilities with
                    # only one 16-key MMA fragment per step, instead of two.
                    facts[f"far{end}.{dest} {expr}"] += 1
                    if end == 64:
                        facts[f"far_full.{dest} {expr}"] += 1
    for count in range(1, 257):
        pv = "pv64x32" if count <= 64 else "pv128x16"
        calls = ("peak128x64", "merge_peak", "sum128x64", "merge_sum", pv, "merge_pv")
        for index, call in enumerate(calls):
            facts[f"stripes{count}.{index} {call}"] += 1
    match = re.fullmatch(r"b\(\*\(b\(dot\),#(\d+)\)\)", cuts["score"])
    if not match:
        raise ValueError("unexpected upstream scale expression")
    return int(match[1])


def peak_order(bits):
    # Scale the BF16 maximum once, or scale all inputs and take the maximum.
    # Ordered pairs cover either permutation. Signed zeros use -0 < +0.
    scale = z.fpBVToFP(z.BitVecVal(bits, 32), ieee.F)
    x, y = z.FPs("low high", ieee.B)

    def scaled(v):
        return ieee.narrow(ieee.widen(v) * scale)

    def le(a, b):
        return z.Or(z.fpLT(a, b), a == b, z.And(z.fpIsZero(a), z.fpIsZero(b), z.fpIsNegative(a)))

    valid = z.And(z.Not(z.fpIsNaN(x)), z.Not(z.fpIsNaN(y)), le(x, y))
    ieee.prove("prefill scaled BF16 maximum is monotone", z.Implies(valid, le(scaled(x), scaled(y))))
    ieee.prove("prefill mask survives scale", scaled(z.fpMinusInfinity(ieee.B)) == z.fpMinusInfinity(ieee.B))
    lo, hi = z.BitVecs("lo hi", 16)
    packed = z.ZeroExt(16, lo) | (z.ZeroExt(16, hi) << 16)
    ieee.prove(
        "prefill probability halves", z.And(z.Extract(15, 0, packed) == lo, z.Extract(31, 16, packed) == hi)
    )


def inactive_packs():
    """An omitted SWA vector contributes no mass. Dense PV still reads its +0 words."""
    start, end, off = z.Ints("window_start window_end pack_base")
    valid = z.And(0 <= start, start < end, end <= 4096, 0 <= off, off < 4096, off % 8 == 0)
    active = z.And(off < end, off + 8 > start)
    visible = z.Or(*(z.And(start <= off + j, off + j < end) for j in range(8)))
    ieee.prove("SWA disjoint pack iff all eight keys are masked", z.Implies(valid, active == visible))

    # The only transcendental fact needed for this optimization is exp(-inf)=+0.
    neg, zero = z.fpMinusInfinity(ieee.F), ieee.f(0)
    peak, partial, total = z.FPs("peak partial total", ieee.F)
    exp = z.Function("exp32", ieee.F, ieee.F)
    mass = exp(neg - peak)
    domain = z.And(
        exp(neg) == zero,
        z.Not(z.fpIsNaN(peak)),
        z.Not(z.fpIsInf(peak)),
        z.Not(z.fpIsNaN(partial)),
        z.Not(z.fpIsNegative(partial)),
        z.fpGT(total, zero),
    )
    ieee.prove(
        "SWA masked vector leaves sum unchanged and stores positive BF16 zero",
        z.Implies(
            domain,
            z.And(
                z.fpMax(peak, neg) == peak,
                mass == zero,
                partial + mass == partial,
                ieee.narrow(mass / total) == ieee.narrow(zero),
            ),
        ),
    )


def aligned_swa():
    # 2047 cached keys, 256 queries. Only the GEMM's width increases.
    # The final pack is wholly inactive or a partial load that stops
    # before the new dot. Its last probability is +0 by inactive_packs.
    j = z.Int("swa_query")
    stop = 2047 + j + 1
    start = z.If(stop > 2048, stop - 2048, 0)
    off, extra = 2296, 2303
    active = z.And(off < stop, off + 8 > start)
    full_load = z.And(off + 8 <= stop, off + 8 > start)
    partial_load = z.And(off < stop, off + 8 > stop, extra < stop)
    ieee.prove(
        "SWA 2304th dot excluded from all 256 softmax rows",
        z.Implies(
            z.And(0 <= j, j < 256),
            z.And(
                start == j,
                stop - start == 2048,
                extra >= stop,
                z.Not(z.And(active, z.Or(full_load, partial_load))),
            ),
        ),
    )
    # This is the already-masked next V row from the dense computation.
    # Numeric neutrality is unconditional on finite inputs. Track the
    # precise exception to bit identity when the accumulator is -0.
    acc, value = z.FP("pv_acc", ieee.F), z.FP("next_value", ieee.B)
    finite = z.And(
        z.Not(z.fpIsNaN(acc)), z.Not(z.fpIsInf(acc)), z.Not(z.fpIsNaN(value)), z.Not(z.fpIsInf(value))
    )
    zero = ieee.f(0)
    result = z.fpFMA(ieee.RN, zero, ieee.widen(value), acc)
    change_sign = z.And(z.fpIsZero(acc), z.fpIsNegative(acc), z.Not(z.fpIsNegative(value)))
    ieee.prove(
        "SWA zero-probability FMA preserves numeric value, tracks signed zero",
        z.Implies(finite, z.And(z.fpEQ(result, acc), result == z.If(change_sign, zero, acc))),
    )


def full_stripes():
    """Eliminating validity checks must preserve every load, score and PV tile."""
    past, count, query, split, index = z.Ints("past count query split index")
    n, end = past + count, past + query + 1
    # run() sees ceildiv(stride, stripe) rather than the raw key count.
    stride = (n + 15) / 16 * 16
    segments = (stride + 4095) / 4096
    ieee.prove(
        "prefill 16-key alignment preserves the 64/65-stripe PV switch",
        z.Implies(
            z.And(1 <= n, n <= 1048576),
            z.And(
                segments == (n + 4095) / 4096,
                1 <= segments,
                segments <= 256,
                (segments <= 64) == (n <= 262144),
            ),
        ),
    )
    domain = z.And(
        past >= 8192,
        1 <= count,
        count <= 512,
        n <= 1048576,
        0 <= query,
        query < count,
        0 <= split,
        split < (n + 4095) / 4096,
        0 <= index,
        index < 4096,
    )
    full = split < past / 4096
    key = split * 4096 + index
    ieee.prove(
        "Full stripe is history for every active query",
        z.Implies(z.And(domain, full), z.And(key < past, key < end, (split + 1) * 4096 <= n)),
    )
    for step in (64, 32, 16):
        base = key / step * step
        tile = base + index % step / 16 * 16
        mask = z.And(z.Not(full), base + step > end, key >= end)
        ieee.prove(
            f"Full and tail step {step} preserve K/V, mask and PV predicate",
            z.Implies(
                domain,
                z.And(
                    z.Or(full, key < n) == (key < n),
                    mask == (key >= end),
                    z.Or(full, tile < end) == (tile < end),
                ),
            ),
        )


def warp_maps():
    # Both passes producing statistics and the subsequent PV pass visit the
    # same (token, head, key). Invert lane, register and halfword for each.
    q, h, k, end, count = z.Ints("query head key end tile_queries")
    # Both dispatch widths (512 and 128) and every partial final tile.
    # The device's Rows constant counts heads, not queries.
    domain = z.And(
        1 <= count, count <= 512, 0 <= q, q < count, 0 <= h, h < 16, 0 <= k, k < 4096, 0 <= end, end <= 4096
    )
    lane = h % 8 * 4 + k % 8 / 2
    reg = h / 8 + k % 16 / 8 * 2
    for rows, step in ((128, 64), (64, 32), (128, 16)):
        blocks = (count * 16 + rows - 1) / rows
        block = q * 16 / rows
        row_base = block * rows
        warp = q * 16 % rows / 16
        row = row_base + warp * 16
        base = k / step * step
        t = k % step / 16
        kk = base + 16 * t + lane % 4 * 2 + reg / 2 * 8 + k % 2
        masked = z.And(base + step > end, kk >= end)
        stat = row + lane / 4 + reg % 2 * 8
        ieee.prove(
            f"prefill {rows} x {step} warp, register and tail mask",
            z.Implies(
                domain,
                z.And(
                    0 <= block,
                    block < blocks,
                    0 <= warp,
                    warp < 2 * rows // 32,
                    0 <= lane,
                    lane < 32,
                    0 <= reg,
                    reg < 4,
                    0 <= t,
                    t < step // 16,
                    row / 16 == q,
                    stat == 16 * q + h,
                    stat < count * 16,
                    kk == k,
                    masked == (k >= end),
                    z.Implies(k < end, base + 16 * t < end),
                ),
            ),
        )
        # The last CTA can launch extra complete warps. The stats read
        # predicate and the early return protect exactly the inactive ones.
        launched = z.And(1 <= count, count <= 512, 0 <= q, q < blocks * (rows // 16), 0 <= h, h < 16)
        ieee.prove(
            f"prefill {rows} x {step} 1..512 queries and tail warps",
            z.Implies(launched, z.And((row < count * 16) == (q < count), (stat < count * 16) == (q < count))),
        )
        if step in (32, 16):
            # A warp retains the same eight accumulators for the entire
            # stripe. In both loops the contributing tiles are exactly
            # 0..ceil(end/16)-1, in that order, including the partial tile.
            ordinal = (base / step) * (step // 16) + t
            ieee.prove(
                f"prefill PV step {step} ordered MMA prefix",
                z.Implies(
                    domain,
                    z.And(
                        ordinal == k / 16,
                        (base + 16 * t < end) == (ordinal < (end + 15) / 16),
                        (step + t * 16 + k % 16) == step + k % step,
                    ),
                ),
            )

        # Query and key/value panels share the eight-BF16 vector map.
        cta = 2 * rows
        for panel_rows in (rows, step):
            indices = sorted(
                divmod(i * cta + th, 16) for i in range(panel_rows * 16 // cta) for th in range(cta)
            )
            if indices != list(product(range(panel_rows), range(16))):
                raise ValueError("incorrect prefill panel coordinates")
    groups = [(i,) for i in range(32)]
    for delta in (2, 1):
        groups = [leaves + groups[i ^ delta] for i, leaves in enumerate(groups)]
    for lane, leaves in enumerate(groups):
        first = lane // 4 * 4
        if sorted(leaves) != list(range(first, first + 4)):
            raise ValueError("prefill XOR reduction crossed heads")

    # All three passes must recompute a score using identical MMA coordinates
    # in identical order. This is stronger than merely seeing equivalent sums.
    def path(step, key):
        start = key // step * step
        tile = key % step // 16
        return [(start + tile * 16, d * 16) for d in range(128 // 16)]

    for key in range(4096):
        expected = [(key // 16 * 16, d) for d in range(0, 128, 16)]
        if any(path(step, key) != expected for step in (64, 32, 16)):
            raise ValueError("inconsistent QK replay schedule")
    print("COVER score-free panel loads, four-lane XOR groups and identical QK MMA order")
