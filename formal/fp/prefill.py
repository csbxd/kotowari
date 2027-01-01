"""Score-free long prefill obligations in addition to the shared MMA map."""

import re
from hashlib import sha256
from itertools import product

import ieee
import z3 as z
from oracle import scalar

# The PTX fragment interpretation is shared with fused.py. This additional
# digest binds the reviewed warp loops, member ordering, and launch sequence.
DIGEST = "bbc94de4f7919b0a880574d8804294964da4c46bead812102ccfb392bc1434a4"


def bind(source, folder, extract):
    if sha256(source.encode()).hexdigest() != DIGEST:
        raise ValueError("review cuda/native_prefill.cuh against the score-free arithmetic proof")
    slices = {
        "stats": r"for \(int i = 0; i < 2; \+\+i\) \{\n        int h = .*?\n    }",
        "mask": r"if \(key \+ Step > valid_end\) \{.*?\n        }",
        "lane": r"for \(int j = 0; j < 4; \+\+j\) \{\n                int i = j % 2;.*?\n            }",
        "scale": r"x = scaled\(B\(x\)\);",
    }
    for name, pattern in slices.items():
        (folder / f"replay_{name}.inc").write_text(extract(source, pattern))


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
    for rows, step in ((128, 64), (64, 32)):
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
        if path(64, key) != expected or path(32, key) != expected:
            raise ValueError("inconsistent QK replay schedule")
    print("COVER score-free panel loads, four-lane XOR groups and identical QK MMA order")
