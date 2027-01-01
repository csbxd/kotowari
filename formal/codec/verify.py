# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==4.15.4.0"]
# ///
"""Prove the BF16 storage contract of cuda/codec.cuh. See docs/formal-codec.md."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import z3 as z
from source import bind, read_source

# Rank::load checks n*k <= (V/4)*H and k % 256 == 0.
MAX_BLOCKS = (101024 // 4) * 6656 // 256


class Counterexample(Exception):
    pass


def prove(name, claim, *domain):
    solver = z.Solver()
    solver.set(timeout=30000)
    solver.add(*domain)
    if solver.check() != z.sat:
        raise RuntimeError(f"{name} has an empty or undecided domain")
    solver.add(z.Not(claim))
    result = solver.check()
    if result == z.sat:
        raise Counterexample(f"{name} failed with {solver.model()}")
    if result != z.unsat:
        raise RuntimeError(f"{name} undecided ({solver.reason_unknown()})")


def bv(x):
    return z.BitVecVal(x, 32)


def byte(u, j):
    return z.Extract(j * 8 + 7, j * 8, u)


def layout(src):
    size = z.BitVec("bytes_before_alignment", 64)
    rounded = (size + 15) & ~z.BitVecVal(15, 64)
    prove(
        "spill_start rounds up to a 16-byte boundary",
        z.And(z.UGE(rounded, size), z.ULT(rounded - size, 16), (rounded & 15) == 0),
        z.ULE(size, MAX_BLOCKS * 386),
    )
    n, k, row, col = z.Ints("n k row col")
    blocks = n * k / 256
    cols = k / 256
    group = row * cols + col
    prove(
        "Matrix::bytes and mv row mapping",
        z.And(
            blocks == n * cols,
            blocks * 512 == n * k * 2,
            0 <= group,
            group < blocks,
            256 * group == row * k + 256 * col,
        ),
        n > 0,
        k > 0,
        k % 256 == 0,
        n * k <= MAX_BLOCKS * 256,
        row >= 0,
        row < n,
        col >= 0,
        col < cols,
    )

    count, b, i, j, slot = z.Ints("blocks b lane j slot")
    tid = b * 32 + i
    grid = (count + 3) / 4
    idx = z.Int("idx")
    start = (count * 386 + 15) / 16 * 16
    d, header, tail = b * 384, count * 384 + b * 2, start + idx * 16
    lo, code, entry = d + i * 8, d + 256 + i * 4, tail + slot * 2
    prove(
        "grid coverage, typed loads, disjoint planes and integer bounds",
        z.And(
            tid / 128 < grid,
            tid % 128 % 32 == i,
            tid / 32 == b,
            b * 256 + i * 8 + j == tid * 8 + j,
            tid * 8 + j < count * 256,
            grid * 128 < 2**31,
            d % 128 == 0,
            lo % 8 == 0,
            code % 4 == 0,
            tail % 16 == 0,
            d <= lo,
            lo + 8 <= d + 256,
            d + 256 <= code,
            code + 4 <= d + 384,
            d + 384 <= count * 384,
            count * 384 <= header,
            header % 2 == 0,
            header + 2 <= count * 386,
            count * 386 <= start,
            start <= tail,
            tail <= entry,
            entry + 2 <= tail + 16,
            tail + 16 <= start + src.capacity * 16,
            start + src.capacity * 16 < 2**31,
            count * 512 < 2**31,
        ),
        count > 0,
        count <= MAX_BLOCKS,
        idx >= 0,
        idx < src.capacity,
        b >= 0,
        b < count,
        i >= 0,
        i < 32,
        j >= 0,
        j < 8,
        slot >= 0,
        slot < 8,
    )
    thread = z.Int("thread")
    prove(
        "encode and unpack accept exactly the same complete warps",
        (thread / 32 < count) == (thread < count * 32),
        count > 0,
        count <= MAX_BLOCKS,
        thread >= 0,
        thread < grid * 128,
    )
    bb, ii, ss = z.Ints("other_b other_lane other_slot")
    later_lane = z.Or(b < bb, z.And(b == bb, i < ii))
    idx2 = z.Int("idx2")
    later_slot = z.Or(idx < idx2, z.And(idx == idx2, slot < ss))
    prove(
        "distinct lanes and slots never overlap",
        z.And(
            z.Implies(
                later_lane,
                z.And(
                    lo + 8 <= bb * 384 + ii * 8,
                    code + 4 <= bb * 384 + 256 + ii * 4,
                    tid * 8 + 8 <= (bb * 32 + ii) * 8,
                ),
            ),
            z.Implies(b < bb, header + 2 <= count * 384 + bb * 2),
            z.Implies(later_slot, entry + 2 <= start + idx2 * 16 + ss * 2),
        ),
        i >= 0,
        i < 32,
        ii >= 0,
        ii < 32,
        slot >= 0,
        slot < 8,
        ss >= 0,
        ss < 8,
    )


def streaming(src, *, allow_alias=False):
    # Model any one byte write between the verifying and streaming reads.
    # Induct over such writes while the matrix allocation stays read-only.
    count, group, lane, store = z.Ints("groups group lane store")
    extent = (count * 386 + 15) / 16 * 16 + src.capacity * 16
    memory = z.Array("verified", z.IntSort(), z.BitVecSort(8))
    later = z.Store(memory, store, z.BitVec("stored_byte", 8))
    domain = [count > 0, count <= MAX_BLOCKS, group >= 0, group < count, lane >= 0, lane < 32]
    if not allow_alias:
        domain.append(z.Or(store < 0, store >= extent))

    def load(buf, addr, width):
        return z.Concat(*(buf[addr + j] for j in reversed(range(width))))

    base = group * src.body_stride
    for width, pointer, shift, plane in (
        (8, base + lane * 8, src.low_shift, 0),
        (4, base + src.code_offset + lane * 4, src.code_shift, 256),
    ):
        expected = group * 384 + plane + lane * width
        hinted = pointer + shift * width
        prove(
            f"ordinary unpack and streaming mv read the encoded {width}-byte word",
            z.And(
                expected == pointer,
                hinted == pointer,
                hinted % width == 0,
                0 <= hinted,
                hinted + width <= count * 384,
                load(memory, pointer, width) == load(later, hinted, width),
            ),
            *domain,
        )
    # Include headers and the spill table, which use ordinary reads in both paths.
    address = z.Int("encoded_byte")
    prove(
        "other buffers cannot modify a live encoded byte",
        later[address] == memory[address],
        *domain,
        address >= 0,
        address < extent,
    )


def maximum():
    u = z.ZeroExt(16, z.BitVec("u", 16))
    high = z.LShR(u, 8) & 127
    sign = z.LShR(u, 15)
    exponent = (high << 1) | z.LShR(u & 255, 7)
    fraction = u & 127
    prove(
        "BF16 sign, eight exponent bits and seven fraction bits",
        z.And(z.ULE(high, 127), (sign << 15) | (exponent << 7) | fraction == u),
    )
    # Invariant under both the 8 local updates and the warp maximum.
    prev, h, old = z.BitVecs("prev h old", 32)
    mx = z.If(z.UGT(h, prev), h, prev)
    prove(
        "maximum dominates every previously seen high field",
        z.And(
            z.ULE(h, mx),
            z.ULE(old, mx),
            z.ULE(7, mx),
            z.ULE(mx, 127),
            z.ULE(mx - 7, 120),
            z.ULE(old, (mx - 7) + 7),
        ),
        z.ULE(7, prev),
        z.ULE(prev, 127),
        z.ULE(h, 127),
        z.ULE(old, prev),
    )


def ranks(src):
    # Unroll all 32 lanes for *any* ballot mask. Applying this eight times
    # gives the exclusive prefix of the flags in (j, lane) order.
    mask = z.BitVec("mask", 32)

    def popc(m):
        return sum(z.ZeroExt(31, z.Extract(t, t, m)) for t in range(32))

    prefix = bv(0)
    relations = []
    for i in range(32):
        at = popc(mask & ((bv(1) << i) - src.prefix_sub))
        relations.append(at == prefix)
        prefix += z.ZeroExt(31, z.Extract(i, i, mask))
    prove("ballot exclusive prefix", z.And(*relations, prefix == popc(mask)))

    # The warp sum and the eight ballot popcounts count precisely the same flags.
    masks = [z.BitVec(f"mask{j}", 32) for j in range(8)]
    lanes = [sum(z.ZeroExt(31, z.Extract(i, i, m)) for m in masks) for i in range(32)]
    prove("group count equals sum of ballot popcounts", sum(lanes) == sum(popc(m) for m in masks))

    # Induct over the 256 flags. Only accepted groups write spill slots.
    seen, cnt, slot = z.Ints("seen cnt slot")
    escape = z.Bool("escape")
    after = cnt + z.If(escape, 1, 0)
    was = slot <= cnt
    write = z.And(escape, slot == cnt + 1)
    prove(
        "exception allocation invariant",
        z.And(
            cnt <= after,
            after <= seen + 1,
            after <= 256,
            z.Implies(escape, cnt < after),
            z.Not(z.And(was, write)),
            (slot <= after) == z.Or(was, write),
            z.Implies(z.And(escape, after <= 7), z.And(1 <= cnt + 1, cnt + 1 <= 7)),
        ),
        0 <= seen,
        seen < 256,
        0 <= cnt,
        cnt <= seen,
        after <= 7,
        1 <= slot,
        slot <= 7,
    )


def padding(src):
    count, i = z.Ints("count i")
    clear = z.And(i > count, i < src.padding_end)
    header = i == 0
    occupied = z.And(1 <= i, i <= count, i < 8)
    writers = sum(z.If(owns, 1, 0) for owns in (header, occupied, clear))
    prove(
        "exactly one writer per uint4 trailer slot, none out of range",
        writers == z.If(i < 8, 1, 0),
        0 <= i,
        i < 32,
        0 <= count,
        count <= 7,
    )


def trailer():
    count = z.BitVec("count", 32)
    head = z.Extract(15, 0, count)
    slots = [head] + [z.BitVec(f"slot{s}", 16) for s in range(1, 8)]
    t = [z.Concat(slots[k + 1], slots[k]) for k in range(0, 8, 2)]
    facts = [(t[0] & 255) == count]
    for j in range(1, 8):
        v = z.LShR(t[0 if j < 2 else 1 if j < 4 else 2 if j < 6 else 3], (j & 1) * 16)
        facts.append(z.Extract(15, 0, v) == slots[j])
    prove("little-endian uint4 trailer", z.And(*facts), z.UGT(count, 0), z.ULE(count, 7))


def patch(src):
    # Even slots may bring 16 extra bits from the next slot. They are arbitrary.
    i, j, hi, lane, a, h = z.BitVecs("writer_i writer_j hi reader_i a h", 32)
    entry = z.Extract(15, 0, (hi << 8) | (i * 8 + j))
    v = z.Concat(z.BitVec("neighbor", 16), entry)
    match = (z.LShR(v, 3) & 31) == lane
    upper = (v & 4) != 0
    shift = (v & 3) * 8
    m = bv(src.patch_mask) << shift
    x = (z.LShR(v, 8) & 127) << shift
    new_a = z.If(z.And(match, z.Not(upper)), (a & ~m) | x, a)
    new_h = z.If(z.And(match, upper), (h & ~m) | x, h)
    facts = []
    for k in range(8):
        old = byte(a if k < 4 else h, k % 4)
        new = byte(new_a if k < 4 else new_h, k % 4)
        own = z.And(i == lane, j == k)
        facts.append(new == z.If(own, (old & 128) | byte(hi, 0), old))
    prove(
        "one patch preserves sign and every other word",
        z.And(*facts),
        z.ULT(i, 32),
        z.ULT(j, 8),
        z.ULT(lane, 32),
        z.ULT(hi, 128),
    )


def permute(lo, high, selector):
    pair = z.Concat(high, lo)
    return z.Concat(*(byte(pair, (selector >> (4 * j)) & 7) for j in reversed(range(4))))


def permutation(src):
    l0, l1, a, h = z.BitVecs("l0 l1 a h", 32)
    v = [
        permute(low, upper, sel)
        for low, upper, sel in zip((l0, l0, l1, l1), (a, a, h, h), src.selectors, strict=True)
    ]
    facts = []
    for j in range(8):
        x = v[0 if j < 2 else 1 if j < 4 else 2 if j < 6 else 3]
        item = x & 0xFFFF0000 if j & 1 else x << 16
        expected = z.Concat(byte(a if j < 4 else h, j % 4), byte(l0 if j < 4 else l1, j % 4))
        index = (j % 2) * 16
        facts.extend(
            [z.Extract(index + 15, index, x) == expected, item == z.Concat(expected, z.BitVecVal(0, 16))]
        )
    prove("uint4 byte order and item bit cast", z.And(*facts))


def singleton():
    # A non-escaping lane contributes zero. A sole escape may itself encode as zero.
    n, m = z.Ints("left_count right_count")
    v, w = z.BitVecs("left_value right_value", 32)
    hit = z.Bool("hit")
    next_n, next_v = n + z.If(hit, 1, 0), z.If(hit, w, v)
    prove(
        "last local escape equals the only escape when count is one",
        z.And(
            next_n <= 8,
            z.Implies(next_n == 0, next_v == 0),
            z.Implies(next_n == 1, next_v == (v | z.If(hit, w, bv(0)))),
        ),
        0 <= n,
        n < 8,
        z.Implies(n == 0, v == 0),
    )
    prove(
        "warp OR recovers the sole record without using a nonzero sentinel",
        z.And(z.Implies(n + m == 0, (v | w) == 0), z.Implies(n + m == 1, (v | w) == z.If(n == 1, v, w))),
        n >= 0,
        m >= 0,
        z.Implies(n == 0, v == 0),
        z.Implies(m == 0, w == 0),
    )


def tags(src):
    count, hi, base, pos, idx = z.BitVecs("count hi base pos idx", 32)
    v = (hi << 8) | pos
    inline = z.And(count == 1, z.UGE(z.LShR(v, 8) + src.distance, base))
    header = z.If(inline, base | (((v & 255) + src.position_offset) << 6), base)
    spill = z.And(count != 0, header == base)
    header = z.If(spill, header | 0x8000 | (idx << 6), header)
    t = z.ZeroExt(16, z.Extract(15, 0, header))
    expected_inline = z.And(count == 1, z.UGE(hi + 8, base))
    prove(
        "the three disjoint tags recover base and their exact position or spill index",
        z.And(
            t & 63 == base,
            (z.ULT(t, 64)) == (count == 0),
            z.And(z.UGE(t, 64), z.ULT(t, 0x8000)) == expected_inline,
            z.Implies(expected_inline, z.LShR(t, 6) - 1 == pos),
            z.UGE(t, 0x8000) == spill,
            spill == z.And(count > 0, z.Not(expected_inline)),
            z.Implies(spill, (z.LShR(t, 6) & src.index_mask) == idx),
        ),
        z.ULE(base, 63),
        z.ULE(count, 7),
        z.ULE(hi, 127),
        z.ULE(pos, 255),
        z.Implies(count == 1, z.ULT(hi, base)),
        z.ULT(idx, 512),
    )


def subtract(src):
    # The result on the targeted byte is proved separately from the absence
    # of cross-byte borrow. Both 32-bit words may otherwise contain any bits.
    i, j, lane, a, h = z.BitVecs("writer_i writer_j reader_i a h", 32)
    pos = i * 8 + j
    match = z.LShR(pos, 3) == lane
    upper = (pos & 4) != 0
    bias = bv(src.bias) << ((pos & 3) * 8)
    new_a = z.If(z.And(match, z.Not(upper)), a - bias, a)
    new_h = z.If(z.And(match, upper), h - bias, h)
    bounds = [z.ULT(i, 32), z.ULT(j, 8), z.ULT(lane, 32)]
    facts = []
    for k in range(8):
        old = byte(a if k < 4 else h, k % 4)
        new = byte(new_a if k < 4 else new_h, k % 4)
        own = z.And(i == lane, j == k)
        bounds.append(z.Implies(own, z.UGE(old & 127, 8)))
        facts.append(new == z.If(own, old - 8, old))
    prove("short correction cannot borrow from a neighboring byte", z.And(*facts), *bounds)


def roundtrip(src):
    # One arbitrary lane. Its eight input words jointly constrain c, a and h.
    # Other lanes enter only through the warp maximum and exception positions.
    u = [z.BitVec(f"u{j}", 16) for j in range(8)]
    base = z.BitVec("base", 32)
    low = [bv(0), bv(0)]
    c = bv(0)
    hi = []
    for j, word in enumerate(u):
        x = z.ZeroExt(16, word)
        hi.append(z.LShR(x, 8) & 127)
        low[j // 4] |= (x & 255) << (8 * (j % 4))
        shift = 8 * (j % 4) + 4 * (j // 4)
        c |= z.LShR(x, src.sign_shift) << (3 + shift)
        c |= ((hi[j] - base) & 7) << shift

    repeated = base * 0x01010101
    a = ((c & 0x07070707) + repeated) | ((c << 4) & 0x80808080)
    h = ((z.LShR(c, 4) & 0x07070707) + repeated) | (c & 0x80808080)

    count = z.Int("count")
    bounds = [z.ULE(base, 63), 0 <= count, count <= 7]
    facts = []
    for j in range(8):
        escape = z.ULT(hi[j], base)
        before = z.Int(f"before{j}")
        bounds.extend(
            [z.ULE(hi[j], base + 7), 0 <= before, before <= count, z.Implies(escape, before < count)]
        )
        upper = byte(a if j < 4 else h, j % 4)
        # tags + singleton: only this case permits the short correction.
        short = z.And(escape, count == 1, z.UGE(hi[j] + src.distance, base))
        facts.append(z.Implies(short, z.UGE(upper & 127, 8)))
        upper = z.If(short, upper - 8, upper)
        # ranks + trailer + patch: exactly one selected slot per spilled
        # escape, every other decoded slot leaves this byte untouched.
        for slot in range(1, 8):
            own = z.And(slot <= count, escape, z.Not(short), slot == before + 1)
            upper = z.If(own, (upper & 128) | byte(hi[j], 0), upper)
        word = z.Concat(upper, byte(low[j // 4], j % 4))
        facts.append(word == u[j])
    prove("all 16 BF16 bits for every admitted group", z.And(*facts), *bounds)


def fallback(src):
    # Linearize only the record allocations, not whole CUDA blocks. An invalid
    # group never reserves a slot. Each failure contributes one atomic error.
    seen, prior_bad, cursor, base, count = z.Ints("seen prior_bad cursor base count")
    raw, short = z.Bools("raw short")
    eligible = z.And(base <= src.base_limit, count <= src.overflow_limit)
    reserve = z.And(eligible, count != 0, z.Not(short))
    after = cursor + z.If(reserve, 1, 0)
    reject = z.Or(z.Not(eligible), z.And(reserve, cursor >= src.capacity))
    bad = prior_bad + z.If(reject, 1, 0)
    packed = z.And(z.Not(raw), bad == 0)
    reset = z.If(packed, src.reset, 0)  # successful verify, memset after fallback, raw starts at zero
    # For any physical record, its ownership bit transitions 0 -> 1 at most
    # once. No write occurs on a reservation beyond the last record.
    index = z.Int("index")
    occupied = index < cursor
    write = z.And(reserve, z.Not(reject), index == cursor)
    prove(
        "unique contiguous atomic reservations, whole-matrix fallback and cursor reset",
        z.And(
            cursor <= after,
            after <= seen + 1,
            after < 2**31,
            z.Not(z.And(occupied, write)),
            (index < after) == z.Or(occupied, write),
            z.Implies(z.And(reserve, z.Not(reject)), cursor < 512),
            prior_bad <= bad,
            bad <= seen + 1,
            bad < 2**31,
            (bad == 0) == z.And(prior_bad == 0, base <= 63, count <= 7, after <= 512),
            z.Implies(packed, z.And(base <= 63, count <= 7, after <= 512)),
            reset == 0,
        ),
        0 <= index,
        index < 512,
        0 <= seen,
        seen < MAX_BLOCKS,
        0 <= prior_bad,
        prior_bad <= seen,
        0 <= cursor,
        cursor <= seen,
        z.Implies(prior_bad == 0, cursor <= 512),
        0 <= count,
        count <= 256,
        0 <= base,
        base <= 120,
        z.Implies(short, count == 1),
    )

    u = z.BitVecs("u0 u1 u2 u3", 32)
    v = z.BitVecs("v0 v1 v2 v3", 32)
    diff = bv(0)
    for x, y in zip(u, v):
        diff |= x ^ y
    prior = z.Int("prior")
    errors = prior + z.If(diff != 0, 1, 0)
    prove(
        "unpack<true> never accepts any differing bit",
        z.And(errors < 2**31, (errors == 0) == z.And(prior == 0, *(x == y for x, y in zip(u, v)))),
        0 <= prior,
        prior < MAX_BLOCKS * 32,
    )


def mutations(codec, engine, ops):
    cases = (
        ("cd |= (u >> 15)", "cd |= (u >> 14)", roundtrip),
        ("((1u << i) - 1)", "((1u << i) - 0)", ranks),
        ("i > count && i < 8", "i > count && i < 7", padding),
        ("unsigned m = 127u", "unsigned m = 255u", patch),
        ("__byte_perm(l.x, a, 0x5140)", "__byte_perm(l.x, a, 0x5141)", permutation),
        ("|| count > 7", "|| count > 8", fallback),
        ("if (base > 63", "if (base > 64", fallback),
        ("slots = 512", "slots = 513", fallback),
        ("err[1] = 0", "err[1] = 1", fallback),
        ("(v >> 8) + 8", "(v >> 8) + 9", roundtrip),
        ("((v & 255) + 1)", "((v & 255) + 0)", tags),
        ("unsigned bias = 8u", "unsigned bias = 7u", subtract),
        ("(t >> 6) & 511", "(t >> 6) & 255", tags),
        ("size_t(b) * 384;\n    auto *lo", "size_t(b) * 380;\n    auto *lo", streaming),
        ("unsigned *>(d + 256) + i", "unsigned *>(d + 252) + i", streaming),
        ("__ldcs(lo)", "__ldcs(lo + 1)", streaming),
        ("__ldcs(hi)", "__ldcs(hi + 1)", streaming),
    )
    for old, new, check in cases:
        changed = bind(codec.replace(old, new, 1), engine, ops)
        try:
            check(changed)
        except Counterexample:
            continue
        raise RuntimeError(f"Missing counterexample for {new}")
    try:
        streaming(bind(codec, engine, ops), allow_alias=True)
    except Counterexample:
        pass
    else:
        raise RuntimeError("A concurrent write to the matrix must invalidate the guarantee")
    guards = (
        (codec.replace("blocks * 386", "blocks * 385", 1), engine),
        (
            codec,
            engine.replace(
                "cudaMemsetAsync(bad, 0, 2 * sizeof(int)", "cudaMemsetAsync(bad, 0, sizeof(int)", 1
            ),
        ),
        (codec.replace("Streaming = false", "Streaming = true", 1), engine),
        (codec.replace("Pack ? expand<true>", "Pack ? expand<false>", 1), engine),
        (codec.replace("item(v, j)", "item(v, j ^ 1)", 1), engine),
        (codec, engine.replace("if (!ld && t <= DW)", "w.data[0] = 0; if (!ld && t <= DW)", 1)),
    )
    for changed_codec, changed_engine in guards:
        try:
            bind(changed_codec, changed_engine, ops)
        except ValueError:
            continue
        raise RuntimeError("Unreviewed source mutation went undetected")
    return len(cases) + 1, len(guards)


def host_test():
    source = Path(__file__).resolve().with_name("host.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "codec"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fno-strict-aliasing", source, "-o", binary], check=True)
        subprocess.run([binary], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="also compile and test codec.cuh with C++17")
    args = parser.parse_args()
    files = read_source()
    src = bind(*files)
    layout(src)
    streaming(src)
    maximum()
    ranks(src)
    padding(src)
    trailer()
    singleton()
    tags(src)
    subtract(src)
    patch(src)
    permutation(src)
    roundtrip(src)
    fallback(src)
    counterexamples, guards = mutations(*files)
    print(
        f"PASS codec (Z3 {z.get_version_string()}): BF16 bit identity, layout, exceptions, "
        f"fallback, streaming loads, {counterexamples} counterexamples and {guards} source guards",
        flush=True,
    )
    if args.cpu:
        host_test()


if __name__ == "__main__":
    main()
