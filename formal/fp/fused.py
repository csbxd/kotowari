"""Finite layout proof for the SM89 long attention fragments.

The ISA's 8x8 ldmatrix and m16n8k16 row.col register layouts are premises.
The code enumerates every fragment entry and output tile, not model values.
"""

import re
from hashlib import sha256
from itertools import product

LAYOUT = "9c48eaecce6e28b7347f254356a073d66ff8d2a1bf10ff10d109bccc2a15e66d"


def fragments():
    for lane, reg, field in product(range(32), range(4), range(2)):
        group = lane // 4
        pair = (lane % 4) * 2 + field

        def load(index, transposed, group=group, pair=pair):
            # Each group of 8 source lanes supplies one 8x8 matrix.
            address_lane = 8 * index + (pair if transposed else group)
            return address_lane % 16, address_lane // 16 * 8 + (group if transposed else pair)

        # PTX ISA, mma.m16n8k16: A and D contain two rows, B contains two
        # groups of 8 contraction coordinates. Two MMAs fill 16 columns.
        a = group + reg % 2 * 8, pair + reg // 2 * 8
        b = pair + reg % 2 * 8, group + reg // 2 * 8
        k = load((0, 2, 1, 3)[reg], False)  # K row-major is consumed as K.T
        if load(reg, False) != a or load(reg, True) != b or k != b[::-1]:
            raise ValueError(f"wrong MMA operand at lane {lane}, register {reg}, field {field}")


def tile(rows, cols, warps, wx, my, mx):
    # One iteration for every FP32 value written by store16 or score_tile.
    destinations = []
    for warp, i, j in product(range(warps), range(my), range(mx)):
        y = (warp // wx * my + i) * 16
        x = (warp % wx * mx + j) * 16
        for lane, reg, field in product(range(32), range(4), range(2)):
            r = y + lane // 4 + reg % 2 * 8
            c = x + lane % 4 * 2 + reg // 2 * 8 + field
            destinations.append((r, c))
    if sorted(destinations) != list(product(range(rows), range(cols))):
        raise ValueError(f"incomplete or repeated MMA tile at {rows} x {cols}")


def bind(source, folder, extract):
    """Compile the real predicates, panel dimensions and vector permutations."""
    (folder / "long_shape.inc").write_text(extract(source, r"template <int Rows> struct Shape .*?\n};"))
    (folder / "long_schedule.inc").write_text(extract(source, r"inline void long_attention\(.*?\n}"))
    for name, labels in (("score", ["qk"]), ("value", ["v", "p"])):
        kernel = extract(source, rf"__global__ void {name}_tile\(.*?\n}}")
        decls = extract(kernel, r"    constexpr int .*?(?=\n    __shared__)")
        stores = re.findall(r"int dst = [^;]+;", kernel)
        for key, store in zip(labels, stores, strict=True):
            decls += f"\nauto {key} = [](int r, int col) {{ {store} return dst; }};"
        (folder / f"long_{name}_shape.inc").write_text(decls)
        if name == "score":
            outer = extract(kernel, r"for \(int off = [^)]+\)")
            inner = extract(kernel, r"for \(int d = 0; [^)]+\)")
            (folder / "long_channels.inc").write_text(f"{outer}\n    {inner}\n")


def check(source):
    # The asm and integer-address expressions below are translated by hand.
    # Reject any unreviewed change before evaluating these obligations.
    cleaned = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    if sha256("".join(cleaned.split()).encode()).hexdigest() != LAYOUT:
        raise ValueError("review cuda/native_long.cuh against the fragment and reduction proofs")
    # The y launch order is independent of reduction order. Require both
    # read and write to use the same stripe index in the captured source.
    denominator = source.split("__global__ void sum_logits(", 1)[1].split("\n}", 1)[0]
    for expr in (
        "int segment = gridDim.y - 1 - blockIdx.y;",
        "int key = segment * stripe +",
        "part[row * gridDim.y + segment] = sum;",
    ):
        if denominator.count(expr) != 1:
            raise ValueError("asymmetric long stripe dispatch")
    for count in range(1, 257):
        slots = [count - 1 - y for y in range(count)]
        if sorted(slots) != list(range(count)) or any(slots[slots[y]] != y for y in range(count)):
            raise ValueError("not a permutation of denominator stripes")
    fragments()
    for rows in (16, 32, 64, 128):
        cta = 128 if rows == 16 else 256
        step = 64
        keys, pv, inc = (128, 64, 32) if rows == 128 else (64, rows, 64)
        # The CTA must cover all score and probability vectors.
        if rows * keys % (8 * cta) or pv * inc % (8 * cta):
            raise ValueError("incomplete score or probability write")
        wy = {16: 1, 32: 2, 64: 2, 128: 4}[rows]
        wx = (cta // 32) // wy
        tile(rows, keys, cta // 32, wx, rows // (16 * wy), keys // (16 * wx))
        wc = 4
        tile(pv, 128, cta // 32, wc, 1 if pv <= 32 else 2, 128 // (16 * wc))
        for r, c in ((rows + keys, step), (rows, keys), (pv, inc), (inc, 128)):
            # The index th + i*cta owns one 8-value pack. The stat lookup
            # and the probability row use its same quotient by (inc/8).
            packs = sorted(
                divmod(th + i * cta, c // 8) for th in range(cta) for i in range(r * c // 8 // cta)
            )
            if packs != list(product(range(r), range(c // 8))):
                raise ValueError("misaligned pack ownership")
        # XOR tree over one row of packs. A warp contains whole rows, and a
        # border of 16 query heads never cuts a warp in the early-return path.
        width = keys // 8
        groups = [(i,) for i in range(32)]
        d = width // 2
        while d:
            groups = [g + groups[i ^ d] for i, g in enumerate(groups)]
            d //= 2
        for lane, indices in enumerate(groups):
            lo = lane // width * width
            if sorted(indices) != list(range(lo, lo + width)) or 16 * width % 32:
                raise ValueError("peak reduction crosses query rows")
    print("COVER long attention PTX operands, 8 output tile maps, packed reads and peak groups")
