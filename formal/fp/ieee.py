"""IEEE 754 lemmas for the expression checker and fixed, exact counterexamples."""

import z3 as z

B, F = z.FPSort(8, 8), z.Float32()
RN = z.RNE()


def prove(name, proposition):
    if z.is_implies(proposition):
        # Keep the counterexample query non-incremental. In particular
        # Z3 can then simplify the constant FP32 multiplier before SAT.
        domain = z.Solver()
        domain.set(timeout=60000)
        domain.add(proposition.arg(0))
        if domain.check() != z.sat:
            raise RuntimeError(f"{name}: empty or undecided input domain")
    solver = z.Solver()
    solver.set(timeout=60000)
    solver.add(z.Not(proposition))
    result = solver.check()
    if result != z.unsat:
        detail = solver.model() if result == z.sat else solver.reason_unknown()
        raise RuntimeError(f"{name}: {result} {detail}")
    print("UNSAT", name)


def f(value):
    return z.FPVal(value, F)


def narrow(x):
    return z.fpToFP(RN, x, B)


def widen(x):
    return z.fpToFP(RN, x, F)


def bf(x):
    return widen(narrow(x))


def lemmas():
    raw, half = z.BitVec("raw", 32), z.BitVec("half", 16)
    x, y = z.fpBVToFP(raw, F), z.fpBVToFP(half, B)
    # Z3 has a single NaN per sort, without a specified payload. Use SMT '='
    # for terms (distinguishes -0 from +0), not IEEE unordered fp.eq.
    high = z.Extract(31, 16, raw + 0x7FFF + (z.LShR(raw, 16) & 1))
    prove(
        "BF16 RNE incl. ties and subnormals", z.Implies(z.Not(z.fpIsNaN(x)), z.fpToIEEEBV(narrow(x)) == high)
    )
    prove(
        "BF16 exact widening",
        z.Implies(z.Not(z.fpIsNaN(y)), z.fpToIEEEBV(widen(y)) == z.Concat(half, z.BitVecVal(0, 16))),
    )
    prove("BF16 round trip", narrow(widen(y)) == y)
    a, b = z.FPs("a b", F)
    prove("RoPE identity scaling", a * f(1) == a)
    prove("RoPE sign and product", z.And(a - b == a + (-b), -a * b == -(a * b), bf(-a) == -bf(a)))
    # BF16 residual addition through the FP32 opmath path.
    v = z.FP("v", B)
    prove("BF16 add via FP32", narrow(widen(y) + widen(v)) == y + v)
    pos = z.BitVec("position", 32)
    encoded = z.fpUnsignedToFP(RN, pos, F)
    prove(
        "exact RoPE input position",
        z.Implies(z.ULT(pos, 1048576), z.fpToUBV(RN, encoded, z.BitVecSort(32)) == pos),
    )


def reduction_indices():
    """Integer certificates for the decompositions across ranks/warps/tiles."""
    col, row, t, n = z.Ints("col row t n")
    for k in (6656, 2048, 9984):
        # Q/G, up, head are row-sharded. O, down are column-sharded.
        shards = 1 if k == 6656 else 2
        local, owner = col % k, col / k
        chunk, lane, j = local / 256, (local / 8) % 32, local % 8
        cols = k // 256
        valid = z.And(0 <= col, col < shards * k, 0 <= row, row < n, n <= 25256, 0 <= t, t < 16)
        # Inverse of (rank, z, lane, j) -> column. There are exactly k*shards
        # iterations, so this right inverse also proves uniqueness.
        weight_index = ((row * cols + chunk) * 32 + lane) * 8 + j
        input_index = ((t * cols + chunk) * 32 + lane) * 8 + j
        prove(
            f"mv k={k} sharded dot cover and operands",
            z.Implies(
                valid,
                z.And(
                    0 <= owner,
                    owner < shards,
                    0 <= chunk,
                    chunk < cols,
                    0 <= lane,
                    lane < 32,
                    0 <= j,
                    j < 8,
                    owner * k + chunk * 256 + lane * 8 + j == col,
                    weight_index == row * k + local,
                    input_index == t * k + local,
                    weight_index < 2**31,
                    input_index < 2**31,
                    t * 25256 + row < 2**31,
                ),
            ),
        )

    # A short/long softmax stripe consists of 2 iterations x 256 threads x 8
    # fields. Independently prove presence and uniqueness for every visible
    # key, and the active portion of the final vector load.
    start, stop, stride = z.Ints("start stop stride")
    stripe = col / 4096
    step, thread, field = (col / 2048) % 2, (col / 8) % 256, col % 8
    off = stripe * 4096 + (step * 256 + thread) * 8
    visible = z.And(0 <= start, start <= col, col < stop, stop <= stride, stride <= 1048576, stride % 16 == 0)
    prove(
        "softmax key cover, tail reads and merge width",
        z.Implies(
            visible,
            z.And(
                0 <= stripe,
                stripe < (stride + 4095) / 4096,
                (stride + 4095) / 4096 <= 256,
                0 <= step,
                step < 2,
                0 <= thread,
                thread < 256,
                0 <= field,
                field < 8,
                off + field == col,
                off + 8 <= stride,
                z.Or(
                    z.And(off + 8 <= stop, off + 8 > start),
                    z.And(off < stop, off + 8 > stop, off + field < stop),
                ),
            ),
        ),
    )
    for width in (128, 512, 2048, 4096):
        # Same inverse for the explicit PV partials (wide tail or narrow MMA).
        part = col / width
        tile = (col % width) / 16
        prove(
            f"PV split={width} cover",
            z.Implies(
                visible,
                z.And(
                    0 <= part,
                    part < (stop + width - 1) / width,
                    0 <= tile,
                    tile < width // 16,
                    part * width + tile * 16 < stop,
                    part * width + tile * 16 + col % 16 == col,
                ),
            ),
        )


def witness(name, reference, changed):
    left, right = [z.simplify(z.fpToIEEEBV(narrow(x))) for x in (reference, changed)]
    if not all(z.is_bv_value(x) and x.as_long() & 0x7F80 != 0x7F80 for x in (left, right)):
        raise RuntimeError(f"{name}: invalid or unresolved witness")
    prove(
        f"{name} unequal (BF16 {left.as_long():04x} vs {right.as_long():04x})",
        narrow(reference) != narrow(changed),
    )


def counterexamples():
    # A real hidden width, one shared balanced FP32 tree in both paths.
    # Instantiate rsqrt by RN(1/RN(sqrt(t))) here only. No libdevice claim.
    def total(x, n):
        if n == 1:
            return x
        twice = total(z.simplify(x + x), n // 2)
        return z.simplify(twice + x) if n % 2 else twice

    def rms(x):
        mean = total(z.simplify(x * x), 6656) * f(1 / 6656)
        return z.simplify(x * (f(1) / z.fpSqrt(RN, mean + f(1e-5))))

    first = bf(rms(f(1 / 1024)))
    witness("missing second RMS (centered weight 0)", rms(first), first)
    d = f(1 / 256)
    witness("FP32 skip over two additions", bf(f(1) + d) + d, (f(1) + d) + d)
    # Three equal logits => three exact exp(0)=1, V=(1,1/256,0).
    # Every reduction here is exact in every order, including the P.V dot.
    p = bf(f(1) / f(3))
    witness("normalizing after PV", p + p * d, (f(1) + d) / f(3))
    dot = f(1) + f(3 / 1024)  # 128-wide dot with two nonzero terms
    witness("unrounded QK before scale", bf(dot) * f(128**-0.5), dot * f(128**-0.5))
    co = f(181 / 256)
    product = f(129 / 128) * co
    witness("unrounded RoPE product", bf(product) - co, product - co)

    # v=(1/2,1/2,1/2,1/2,0,...), unit length. Only x[0] differs.
    def project(x):
        alpha = x * f(0.5) + f(1.5)
        return x - alpha * f(0.5)

    witness("SP before BF16 residual", project(bf(f(1) + d)), project(f(1) + d))
    alpha, v = f(1 + 2**-23), f(1 - 2**-23)
    witness("contracted SP subtraction", f(1) - alpha * v, z.fpFMA(RN, -alpha, v, f(1)))
    # A legal FP32 reassociation, included as a positive control. The
    # relation compares reduction leaves, not the actual rounded sum.
    x, y, t = f(2**24), f(1), f(-(2**24))
    witness("permitted reduction reorder", (x + y) + t, (x + t) + y)


def fused_indices():
    """Long global attention. Connect warp decisions to each output coordinate."""
    past, rows, j, h, key = z.Ints("past rows query head key")
    row, end = j * 16 + h, past + j + 1
    # The inverse of sum_logits's grid reversal maps every visible key
    # back to its former (stripe, thread, iteration, pack word) and slot.
    length = past + rows
    pitch = (length + 15) / 16 * 16
    count = (pitch + 4095) / 4096
    block = count - 1 - key / 4096
    segment = count - 1 - block
    lane, it = key / 8 % 256, key % 4096 / 2048
    start = segment * 4096 + (it * 256 + lane) * 8
    ordinal = it * 8 + key % 8
    nxt = z.If(key % 8 < 7, key + 1, key + 2048 - 7)
    prove(
        "reversed denominator grid preserves logical slot, lane and addition order",
        z.Implies(
            z.And(65536 <= past, 1 <= rows, rows <= 256, length <= 1048576, 0 <= key, key < pitch),
            z.And(
                1 <= count,
                count <= 256,
                0 <= block,
                block < count,
                segment == key / 4096,
                0 <= lane,
                lane < 256,
                0 <= it,
                it < 2,
                start + key % 8 == key,
                start + 8 <= pitch,
                z.Implies(
                    z.And(ordinal < 15, nxt < pitch),
                    z.And(
                        nxt > key,
                        nxt / 4096 == segment,
                        nxt / 8 % 256 == lane,
                        nxt % 4096 / 2048 * 8 + nxt % 8 == ordinal + 1,
                    ),
                ),
            ),
        ),
    )
    valid = z.And(
        65536 <= past,
        past + rows <= 1048576,
        0 <= j,
        j < rows,
        rows <= 256,
        0 <= h,
        h < 16,
        0 <= key,
        key < end,
    )
    for shape in (16, 32, 64, 128):
        # A warp group covers my complete 16-head queries in value_tile.
        # All 32 lanes of an MMA use one common mask decision.
        pv_rows, step = (64, 32) if shape == 128 else (shape, 64)
        my = 1 if pv_rows <= 32 else 2
        row0 = row / pv_rows * pv_rows
        y = (row % pv_rows) / (my * 16) * my * 16
        i = (row / 16) % my
        query = (row0 + y) / 16 + i
        base, k = key / step * step, (key % step) / 16 * 16
        # A peak tile under merge_dot_peaks is partitioned into 256
        # thread-strided lists. Locate this key's unique contributing thread.
        width = 128 if shape == 128 else 64
        peak = key / width
        stat_thread, iteration = peak % 256, peak / 256
        prove(
            f"long attention tile {shape} warp and peak ownership",
            z.Implies(
                valid,
                z.And(
                    0 <= i,
                    i < my,
                    query == j,
                    row0 + y + 16 * i + h == row,
                    base + k < past + query + 1,
                    base + k + key % 16 == key,
                    0 <= stat_thread,
                    stat_thread < 256,
                    iteration >= 0,
                    stat_thread + iteration * 256 == peak,
                    peak < (past + rows + width - 1) / width,
                ),
            ),
        )
