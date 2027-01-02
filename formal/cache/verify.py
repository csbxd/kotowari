# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==4.15.4.0"]
# ///
"""Pointwise refinement of KV storage and masks to an unbounded logical cache."""

import stills
import z3 as z
from cache_source import (
    CAP,
    CHUNK,
    DC,
    DIM,
    DK,
    DW,
    HEADS,
    HISTORY,
    HOST_FULL,
    LANES,
    LOAD_MASK,
    LOAD_SHIFT,
    LONG,
    MEDIA_KIND,
    NORM_CELLS,
    PACKED_BEFORE_SKIP,
    PACKED_GROUPS,
    PREFILL_MIN,
    PREFILL_START,
    PREFILL_WIDE_MIN,
    PREFILL_WIDE_START,
    RING,
    SCORES,
    SM_ALIGN,
    STAT_ROWS,
    STAT_STEP,
    STORE_MASK,
    STRIPE,
    SUM_BIAS,
    SWA_PAD,
    THREADS,
    TILE_FAR,
    TILE_LIMIT,
    TILE_NEAR,
    VALUE_FAR_ROWS,
    VALUE_FAR_STEP,
    VALUE_LIMIT,
    VALUE_ROWS,
    VALUE_STEP,
    VISION_DENSE,
    VISION_DIM,
    VISION_FULL,
    VISION_TILE,
    WIDTH,
    WORKSPACE,
    A,
    F,
    G,
    H,
    V,
    long_shape,
    prefill_events,
    verify_sources,
)

WINDOW = 2048  # Native Muse reference, independent of the CUDA implementation.


def check(label, premises, goal, *, mutant=False):
    s = z.Solver()
    s.set(timeout=15_000)
    s.add(*premises)
    if s.check() != z.sat:
        raise RuntimeError(f"{label}: empty or undecided domain")
    s.add(z.Not(goal))
    result = s.check()
    if result != (z.sat if mutant else z.unsat):
        reason = s.model() if result == z.sat else s.reason_unknown()
        raise RuntimeError(f"{label}: {result} {reason}")
    if mutant:
        model = s.model()
        coords = z.Ints(
            "pos rows commit key query head saved_end shared media_start kind prior_kind "
            "patches previous packed skipped previous_other other_patches"
        )
        coords += z.BitVecs("shared_base vector_row vector_col", 32)
        coords += z.Ints("part grid_y warp column begin end tile_begin tile")
        coords += z.Ints("start image_rows at cover old_data new_data skip_items index staged")
        coords += z.Ints("old_prompt cold_until token_mismatch image_mismatch old_image_mismatch")
        witness = ", ".join(f"{a}={model[a]}" for a in coords if model[a] is not None)
        print(f"counterexample: {label} ({witness})")
    else:
        print(f"proved: {label}")


def small(a, b):
    return z.If(a <= b, a, b)


def large(a, b):
    return z.If(a >= b, a, b)


def between(x, start, end):
    return z.And(start <= x, x < end)


p, t, c, k, j, cap, chunk = z.Ints("pos rows commit key query cap chunk")
STEP = [0 <= p, 1 <= t, t <= chunk, 128 <= chunk, chunk <= CHUNK, p + t <= cap, cap <= CAP]
ROW = [*STEP, between(j, 0, t)]
# A prefill commits all rows. A proposal includes the anchor at row zero.
COMMIT = [*STEP, z.Or(c == t, z.And(t <= DW, 1 <= c, c <= t))]
PAST = small(p, HISTORY)
STREAMING = z.Or(
    z.And(t >= PREFILL_WIDE_MIN, p >= PREFILL_WIDE_START), z.And(t >= PREFILL_MIN, p >= PREFILL_START)
)
# One arbitrary BF16 lane, for either K or V, on any layer and rank. No
# restriction on padding, rejected rows, NaN payloads or an old branch.
old, ref = (z.Array(name, z.IntSort(), z.BitVecSort(16)) for name in ("old", "reference"))


def needed(end):
    return z.And(0 <= k, k < end, k >= end - (WINDOW - 1))


def visible(local):
    return z.And(0 <= k, k <= p + j, k > p + j - WINDOW if local else True)


def copies():
    # Each d2d copies whole BF16 rows. Check the two intervals and both
    # directions of the physical/logical row map, including a wrapped tail.
    written = small(t, RING)
    for name, size, width, count, start, tmp, space in (
        ("SWA load", RING, 128, PAST, p - PAST, 0, chunk + WINDOW),
        ("SWA store", RING, 128, written, p + t - written, PAST + t - written, chunk + WINDOW),
        ("draft load", WINDOW, DK, PAST, p - PAST, 0, WINDOW + DW),
    ):
        at = start % size
        first = small(size - at, count)
        check(
            f"{name} bounds",
            STEP,
            z.And(
                start >= 0,
                first >= 0,
                at + first <= size,
                first <= count,
                count - first <= at,
                tmp >= 0,
                tmp + count <= space,
                space * width * 2 < 2**31,
            ),
        )
        physical = z.If(j < first, at + j, j - first)
        check(
            f"{name} row bijection",
            [*STEP, between(j, 0, count)],
            z.And(
                physical == (start + j) % size,
                (physical - at + size) % size == j,
                tmp + j == start + j - (p - PAST),
            ),
        )


def ring_step(size, *, draft=False, mutant=False):
    # Target stores all proposals before rollback. DFlash stores only the
    # committed prefix. Both truncate a long prefill before writing.
    writes = c if draft else t
    count = small(writes, size)
    start = p + writes - count
    slot = k % size
    offset = (slot - start % size + size) % size
    before = z.Implies(needed(p), old[slot] == ref[k])
    after = z.If(offset < count, ref[start + offset], old[slot])
    goal = z.And(
        after == ref[k],
        z.If(k < p, z.And(needed(p), offset >= count), z.And(offset < count, start + offset == k)),
    )
    domain = [*COMMIT, before, needed(p + c)]
    if mutant:
        domain += [p == 2048, t == 16, c == 1, k == 2]
        goal = after == ref[k]  # demand differing BF16 payloads, not just a slot collision
    name = "draft" if draft else "SWA"
    check(f"{name} ring induction, size={size}", domain, goal, mutant=mutant)


def global_step():
    # The array beyond a checkpoint can contain *anything*. First replace
    # [pos,pos+rows); future operations may retain only [0,pos+commit).
    a = z.Int("retained_checkpoint")
    before = z.Implies(between(k, 0, p), old[k] == ref[k])
    after = z.If(between(k, p, p + t), ref[k], old[k])
    check(
        "global branch, stale suffix and rollback",
        [*COMMIT, before, 0 <= a, a <= p, between(j, 0, t)],
        z.And(
            z.Implies(k < a, after == old[k]),
            z.Implies(z.Or(visible(False), between(k, 0, p + c)), after == ref[k]),
            z.Implies(z.And(j < c, visible(False)), k < p + c),
        ),
    )
    n = 1_048_576
    check(
        "FULL_BENCH final chunk replay",
        [*STEP, cap == n, p + t == n, t == chunk, chunk >= 4096],
        z.And(t - 128 > 0, p + t - 128 == cap - 128, p + t - 128 >= p + WINDOW),
    )


def decode_tail():
    # At entry to next, the first proposal is the pending anchor, and the
    # first c-1 samples equal the remaining accepted inputs (sampling/verify.py).
    # Every already forwarded forced header row counts as one input and
    # one output. first contributes just one output and no new KV.
    prompt, forced, emitted = z.Ints("prompt forced emitted")
    domain = [
        *COMMIT, t <= DW, prompt > 0, 0 <= forced, forced < emitted,
        p == prompt + emitted - 1, p + t < cap,
    ]
    check(
        "first sample leaves the forced prefix intact",
        [*domain, emitted == forced + 1],
        p == prompt + forced,
    )
    # After this reply, [0, c) of the block has been committed. The last
    # sampled ID is an input only to a later step. Its KV cannot be reused.
    end = prompt + emitted + c - 1
    source = z.If(j == 0, emitted - 1, emitted + (j - 1))
    check(
        "decode continuation covers the anchor and only verified inputs",
        [*domain, between(j, 0, c)],
        z.And(end == p + c, end < cap, p + j == prompt + source,
              between(source, forced, emitted + c - 1)),
    )
    check(
        "publishing the pending sample reads a rejected row",
        [*domain, c < t, k == p + c],
        z.Implies(k < end + 1, k < p + c),
        mutant=True,
    )
    # The draft ring advances on the whole accepted RPC, even when the
    # caller stops reading the reply. A shorter visible prefix is unsafe.
    check(
        "resuming after only one emission of a longer DFlash commit",
        [*domain, p == WINDOW, c == DW, needed(p), needed(p + 1), between(j, 0, c)],
        k % WINDOW != (p + j) % WINDOW,
        mutant=True,
    )
    row = c - 1
    check(
        "live logits belong to the last committed input on each rank",
        domain,
        z.And(p + row == end - 1, between(row, 0, t), row * V + V <= DW * V),
    )
    check(
        "using the last proposed logits after rejection",
        [*domain, c < t],
        p + t - 1 == end - 1,
        mutant=True,
    )


def prefix():
    # A cut after pos is bounded by size. Otherwise Rust uses size itself
    # or the highest power of two <= size (the contract of usize::ilog2).
    n, m, cut = z.Ints("prompt old_prompt cut")
    size = small(small(large(p, 128), chunk), n - p)
    rounded = size
    for power in range(7, CHUNK.bit_length()):
        rounded = z.If(2**power <= size, 2**power, rounded)
    length = z.If(between(cut, p + 1, p + size + 1), cut - p, z.If(size < chunk, rounded, size))
    check(
        "Plan strictly advances",
        [between(p, 0, n), n <= CAP, 128 <= chunk, chunk <= CHUNK],
        z.And(1 <= length, length <= chunk, p + length <= n),
    )

    # First mismatch indices are the lengths of the corresponding common
    # prefixes. Missing image entries use the end of their respective text.
    token, image, prior = z.Ints("token_mismatch image_mismatch old_image_mismatch")
    enabled, scale, salt = z.Bools("enabled same_scale_bits same_cache_key")
    old_id, new_id = z.Ints("old_id new_id")
    variants = [between(old_id, 0, 4), between(new_id, 0, 4)]
    variant = old_id == new_id
    same_weights = (old_id >= 2) == (new_id >= 2)
    same_sp = old_id % 2 == new_id % 2
    check("four aliases identify both weights and SP", variants,
          variant == z.And(same_weights, same_sp))
    check("SP alone as cache identity", variants, z.Implies(same_sp, same_weights), mutant=True)
    identity = z.And(enabled, variant, scale, salt)
    common = small(small(n, m), small(token, small(image, prior)))
    last, a, b = z.Ints("last_shared new_end old_end")
    live = z.Bool("still_matching")
    extend = z.And(identity, live, a == b, a <= common)
    shared = z.If(extend, a, last)
    # One induction step of zip(...).take_while(...), with last=0 initially.
    check(
        "Prefix::common_tiles stops at the first incompatible tile",
        [
            0 <= last,
            last < a,
            a <= n,
            last < b,
            b <= m,
            0 <= token,
            0 <= image,
            0 <= prior,
            z.Implies(last > 0, z.And(identity, last <= common)),
        ],
        z.And(
            z.Implies(
                shared > 0,
                z.And(identity, shared <= token, shared <= image, shared <= prior, shared <= n, shared <= m),
            ),
            z.Implies(shared > last, z.And(live, a == b, shared == a)),
        ),
    )

    # For sorted saved points rfind(x <= shared) equals this left fold.
    # Sparse retention can remove arbitrary other points, never add a hit.
    at, bound, best = z.Ints("saved_end shared cached")
    candidate = z.If(at <= bound, at, best)
    check(
        "largest compatible checkpoint",
        [0 <= best, best < at, best <= bound],
        z.And(best <= candidate, candidate <= bound, z.Implies(at <= bound, at <= candidate)),
    )
    # A live decode has m actual input IDs, including the already forwarded
    # output. It is usable only at its end. The common cold-schedule bound
    # still limits every fallback checkpoint.
    prompt, cold, tiles = z.Ints("plan_end cold_until common_tiles")
    valid = m > prompt
    exact = z.And(tiles == n, tiles == prompt)
    fallback = z.If(exact, tiles, small(tiles, cold))
    limit = z.If(identity, z.If(z.And(valid, common == m), m, fallback), 0)
    activate = z.And(valid, limit == m)
    selected = z.If(activate, limit, best)
    choices = [
        *variants, between(m, 1, CAP + 1), between(n, 1, CAP + 1),
        0 < prompt, prompt <= m, 0 <= cold, cold <= prompt,
        0 <= tiles, tiles <= common, tiles <= prompt, 0 <= best, best <= limit,
        z.Or(best <= cold, best == prompt),
    ]
    check(
        "live hit or checkpoint respects namespace, tokens, media and input length",
        choices,
        z.And(
            selected <= n, best <= selected,
            z.Implies(selected > 0, z.And(identity, selected <= token, selected <= image, selected <= prior)),
            z.Implies(activate, z.And(selected == m, m > prompt)),
            z.Implies(z.Not(activate), z.And(selected <= tiles, z.Or(selected <= cold, exact))),
        ),
    )
    check(
        "mixed checkpoint is restorable only as a full prompt retry",
        [*choices, z.Not(activate), selected > cold],
        z.And(selected == n, selected == prompt, selected == common),
    )
    # Once a mixed path is taken, intersect the cold plans only through
    # the old cold boundary. An older mixed endpoint cannot become an
    # interior checkpoint of the newly extended prompt.
    overlap = z.Int("cold_overlap")
    new_cold = z.If(selected > cold, overlap, n)
    retain = z.And(at <= limit, z.Or(at <= new_cold, at == n))
    check(
        "a retained mixed checkpoint is still the prompt end",
        [*choices, cold < at, at == prompt, 0 <= overlap, overlap <= cold,
         z.Implies(at <= limit, at <= best)],
        z.Implies(retain, z.And(at == n, selected == n, new_cold <= cold)),
    )
    check(
        "accepting a new image inside otherwise identical decode IDs",
        [*choices, valid, identity, token == m, prior >= m, image < m, m < n],
        selected == m,
        mutant=True,
    )
    # The first cold endpoint strictly beyond the live tail can land at
    # most one chunk past it. Clip that tile on the left before forwarding.
    check(
        "first suffix tile after decode stays within the worker chunk",
        [*choices, activate, *STEP, between(selected, p, p + t), p + t <= n],
        z.And(1 <= p + t - selected, p + t - selected <= chunk, p + t <= cap),
    )
    keep = z.Bool("selected_by_saves")
    branch = [*STEP, p <= bound, bound <= cap, 0 < at, at <= cap, z.Implies(at <= bound, at <= p)]
    safe = z.And(at <= bound, keep)
    check("drop before writing a branch", branch, z.Implies(safe, at <= p))
    check(
        "retaining an incompatible descendant",
        [*branch, p > 0, between(k, p, p + t)],
        z.Implies(keep, k >= at),
        mutant=True,
    )
    # Any retained, positive, old checkpoint implies matching weights.
    # With none retained, a cancelled begin cannot expose the old global KV.
    check("a weight switch drops every positive checkpoint before begin",
          [*branch, *variants, z.Implies(bound > 0, identity), z.Not(same_weights)],
          z.And(p == 0, z.Not(safe)))
    # Model one old point and one new tile. An explicit cancellation check
    # cannot separate a completed worker change from its host list update.
    stops, events = prefill_events()
    (
        compare,
        strict,
        choose,
        drop,
        remove,
        publish,
        begin,
        live_save,
        live_push,
        restore,
        skip,
        take,
        vision,
        forward,
        save,
        push,
    ) = events
    phase = z.Int("completed_through")
    requested = z.Bool("new_checkpoint")
    dropped = z.And(z.Not(safe), phase >= drop)
    removed = z.And(z.Not(safe), phase >= remove)
    posted = z.And(requested, phase >= push)
    check(
        "host and worker agree at prefill cancellation checks",
        [*branch, z.Or(*(phase == stop for stop in stops))],
        z.And(removed == dropped, posted == z.And(requested, phase >= save),
              (phase >= live_push) == (phase >= live_save)),
    )
    check(
        "prefill drop, restore, forward and publish order",
        [*branch, phase >= 0],
        z.And(
            z.Implies(phase >= strict, phase >= compare),
            z.Implies(phase >= choose, phase >= strict),
            z.Implies(phase >= drop, phase >= choose),
            z.Implies(phase >= publish, phase >= choose),
            z.Implies(removed, dropped),
            z.Implies(z.And(phase >= publish, z.Not(removed)), at <= p),
            z.Implies(phase >= begin, phase >= publish),
            z.Implies(phase >= live_save, phase >= begin),
            z.Implies(phase >= live_push, phase >= live_save),
            z.Implies(phase >= restore, phase >= begin),
            z.Implies(phase >= skip, phase >= restore),
            z.Implies(phase >= take, phase >= skip),
            z.Implies(phase >= vision, phase >= take),
            z.Implies(phase >= forward, phase >= vision),
            z.Implies(phase >= save, phase >= forward),
            z.Implies(posted, phase >= save),
        ),
    )
    # An error or cancellation in compare_stills returns before the
    # strict recheck. Only the uncommitted local prefix has changed.
    check(
        "probe abort precedes branch changes and worker commands",
        [*branch, compare <= phase, phase < strict],
        z.And(z.Not(dropped), phase < publish, phase < begin, phase < restore, phase < forward),
    )
    # A restored checkpoint may fall inside an image. Never skip or erase
    # an image if any row intersects the current step.
    start, end = z.Ints("image_begin image_end")
    check(
        "lazy image intersection",
        [*STEP, 0 <= best, best <= p, 0 <= start, end <= cap, between(k, start, end), between(k, p, p + t)],
        z.And(end > best, end > p, start < p + t, between(k, large(start, p), small(end, p + t))),
    )


def media_prefix():
    # One item is either one still or one temporal patch group. Both occupy
    # n/4 positions. The two original tower calls have separate row counts.
    n, previous, total, skipped = z.Ints("patches previous packed skipped")
    start, kind, prior = z.Ints("media_start kind prior_kind")
    other, old_other = z.Ints("other_patches previous_other")
    item = [4 <= n, n <= 16384, n % 4 == 0, between(kind, 0, 2)]
    seen = z.Array("counts", z.IntSort(), z.IntSort())
    added = z.Store(seen, kind, seen[kind] + n)
    # Induct from zero counters over the complete ordered list. Nonoverlap
    # bounds the sum by four times the last consumed text position.
    check(
        "still/video counters preserve disjoint prefix counts",
        [
            *item,
            0 <= start,
            start + n / 4 <= CAP,
            seen[0] >= 0,
            seen[1] >= 0,
            seen[0] + seen[1] <= 4 * start,
            seen[0] % 4 == 0,
            seen[1] % 4 == 0,
        ],
        z.And(
            kind < PACKED_GROUPS,
            added[0] == seen[0] + z.If(kind == 0, n, 0),
            added[1] == seen[1] + z.If(kind == 1, n, 0),
            added[0] + added[1] <= 4 * (start + n / 4),
            added[kind] % 4 == 0,
        ),
    )

    # Hold start, digest and grid fixed. previous and total are the counts
    # for the respective item's modality, not the sums of both counters.
    pack = [*item, n <= total, total % 4 == 0, 0 <= other, other % 4 == 0, total + other <= 4 * CAP]
    common = [
        *pack,
        between(prior, 0, 2),
        n <= previous,
        previous % 4 == 0,
        0 <= old_other,
        old_other % 4 == 0,
        previous + old_other <= 4 * CAP,
        0 <= start,
        start + n / 4 <= CAP,
        0 <= p,
        p <= CAP,
    ]
    old_key = large(n, small(previous, HOST_FULL))
    new_key = large(n, small(total, HOST_FULL))
    same = z.And(kind == prior if MEDIA_KIND else True, old_key == new_key)
    old_rows = large(n, small(previous, VISION_FULL))
    new_rows = large(n, small(total, VISION_FULL))
    same_width = small(previous / 4, NORM_CELLS) == small(total / 4, NORM_CELLS)
    same_class = z.Or(previous == total, z.And(previous >= VISION_FULL, total >= VISION_FULL))
    check(
        "ImageKey modality and linear shape",
        common,
        z.And(old_key == old_rows, new_key == new_rows, same == z.And(kind == prior, same_class)),
    )
    # A different key caps reuse at the start of this image/group, even
    # when the old checkpoint ended partway through it.
    check(
        "restored media preserve modality, linear shape and RMS launch",
        [*common, p <= z.If(same, CAP, start)],
        z.Implies(start < p, z.And(kind == prior, old_rows == new_rows, same_width)),
    )
    fork = [*common, prior == 0, kind == 0, n == 48, previous == 48, total == 96, start == 519, p == 531]
    check(
        "omitting linear_rows from ImageKey",
        [*fork, other == 0, old_other == 0],
        z.Implies(start < p, old_rows == new_rows),
        mutant=True,
    )
    # Replacing a later video by a still leaves the combined count at 96.
    merged = large(n, small(previous + old_other, HOST_FULL)) == large(n, small(total + other, HOST_FULL))
    check(
        "combining still and video cache counts",
        [*fork, old_other == 48, other == 0],
        z.Implies(z.And(merged, start < p), old_rows == new_rows),
        mutant=True,
    )

    # Prefix::new populates both counters before the completed media are
    # skipped. Each later RPC looks up the full counter of that item.
    live = [*pack, skipped >= 0, skipped % 4 == 0, skipped + n <= total]
    packed = z.Store(z.Store(seen, kind, total), 1 - kind, other)
    sent = packed[kind] if PACKED_BEFORE_SKIP else packed[kind] - skipped

    def decoded(count):
        wire = z.If(count == n, 0, count)  # omitted argument defaults to zero
        return z.If(wire == 0, n, wire)

    check(
        "media after a hit still use the full modality pack",
        live,
        z.And(decoded(sent) == total, large(n, small(decoded(sent), VISION_FULL)) == new_key),
    )
    hit = [*live, n == 48, total == 96, skipped == 48]
    check(
        "counting only media after the hit",
        [*hit, kind == 0, other == 0],
        large(n, small(decoded(total - skipped), VISION_FULL)) == new_key,
        mutant=True,
    )
    check(
        "routing video groups to the still counter",
        [*hit, kind == 1, other == 48],
        large(n, small(decoded(packed[0]), VISION_FULL)) == new_key,
        mutant=True,
    )


def checkpoint():
    # transfer_window serializes K then V, rank by rank, optionally with
    # draft layers following the 39 local layers inside each rank.
    rank, layer, kv, byte, saved = z.Ints("rank layer kv byte snapshot_limit")
    # RPCs can truncate unwritten rows; the offline job snapshots the full ring.
    for size in (RING, WINDOW):
        check(
            f"restorable slots, size={size}",
            [0 <= p, p <= CAP, needed(p), z.Or(saved == p, saved == RING)],
            between(k % size, 0, small(saved, size)),
        )
    # Apply this Euclidean inverse twice, once per rank and once per K/V
    # array. Keeping the lemma generic avoids expanding all possible lengths.
    row, stride = z.Ints("serial stride")
    address = row * stride + byte
    check(
        "snapshot byte inverse",
        [row >= 0, stride > 0, between(byte, 0, stride)],
        z.And(address / stride == row, address % stride == byte),
    )
    main_bytes, draft_bytes = small(saved, RING) * 256, small(saved, WINDOW) * DK * 2
    for enabled, draft in ((False, False), (True, False), (True, True)):
        per_rank = 39 * 2 * main_bytes + (5 * 2 * draft_bytes if enabled else 0)
        base = 39 * 2 * main_bytes if draft else 0
        width = draft_bytes if draft else main_bytes
        index = layer if draft else layer - layer / 4
        domain = [
            1 <= saved,
            saved <= CAP,
            between(rank, 0, 2),
            between(kv, 0, 2),
            between(byte, 0, width),
            between(layer, 0, 5 if draft else 52),
            True if draft else layer % 4 != 3,
        ]
        serial = index * 2 + kv
        relative = base + serial * width + byte
        ordinal = serial / 2
        decoded = ordinal if draft else ordinal + ordinal / 3
        check(
            f"snapshot layout, enabled={enabled}, draft={draft}",
            domain,
            z.And(
                between(relative, 0, per_rank),
                rank * per_rank + relative < 2 * per_rank,
                (relative >= 39 * 2 * main_bytes) == draft,
                serial >= 0,
                decoded == layer,
                serial % 2 == kv,
            ),
        )


def draft_taps():
    # tap_feature stores the last min(t,2048) rows; a partially accepted
    # block can only have <= DW rows, so it never has a truncated front.
    off = large(0, t - WINDOW)
    count = small(c, WINDOW)
    check(
        "draft committed tap rows",
        [*COMMIT, between(j, 0, count)],
        z.And(
            p + off + j == p + c - count + j,
            off + j < c,
            j < WINDOW,
            between((p + off + j) % WINDOW, 0, WINDOW),
        ),
    )
    n = z.Int("prompt_length")
    check(
        "CLI tap omission cannot affect final history",
        [*STEP, p + t <= n, n <= cap, p + t <= n - WINDOW],
        z.Implies(between(k, p, p + t), z.Not(needed(n))),
    )
    layer, channel = z.Ints("layer channel")
    h, dh = H, H * 5 // 2
    i = layer / 12 * h + channel
    rank = z.Int("rank")
    check(
        "draft tap and rank ownership",
        [between(layer, 0, 52), between(channel, 0, h), between(rank, 0, 2)],
        z.And(
            (layer % 12 == 1) == z.Or(*(layer == tap for tap in (1, 13, 25, 37, 49))),
            ((i - rank * dh) % 2**32 < dh) == between(i - rank * dh, 0, dh),
            z.Implies(layer % 12 == 1, z.Xor(between(i, 0, dh), between(i - dh, 0, dh))),
        ),
    )


def prepared_rows():
    rank, head, channel = z.Ints("rank head channel")
    lanes = [*ROW, between(rank, 0, 2), between(head, 0, HEADS), between(channel, 0, 128)]
    i = channel % 64
    half = channel / 64
    q = head * 128 + i + half * 64
    key = HEADS * 128 + i + half * 64
    value = HEADS * 128 + i + 128 + half * 64
    check(
        "preparekv Q/K/V lanes and repeat_kv",
        lanes,
        z.And(
            between(q, 0, 2048),
            key == 2048 + channel,
            value == 2176 + channel,
            (rank * HEADS + head) / 16 == rank,
            (j * 2048 + q) / 128 == j * HEADS + head,
            j * 4352 + value < chunk * 4352,
            chunk * 4352 < 2**31,
        ),
    )
    for name, size in (("global", 0), ("SWA", RING), ("draft", WINDOW)):
        past = PAST if size else p
        width = DK if name == "draft" else 128
        limit = WINDOW + DW if name == "draft" else chunk + WINDOW if size else cap
        domain = [*ROW, t <= DW if name == "draft" else True]
        check(f"{name} appended rows", domain, z.And(past + j < limit, limit * width * 2 < 2**31))
        col = k - (p - past)
        slot = k % size if size else k
        before = z.Implies(needed(p) if size else between(k, 0, p), old[slot] == ref[k])
        read = z.If(col < past, old[slot], ref[p + (col - past)])
        check(f"{name} staged KV bits", [*domain, before, between(col, 0, past + t)], read == ref[k])


def ceildiv(n, d):
    return (n + d - 1) / d


def target_mask():
    # native_attention advances by tile, except for a possibly shorter last
    # batch. Check its actual division separately from each in-batch mask.
    limit, u, tile = z.Ints("limit tile_begin tile")
    padded = ceildiv(limit, 16) * 16
    chosen = small(256, SCORES / (HEADS * padded))
    check(
        "tile capacity",
        [1 <= limit, limit <= CAP],
        z.And(1 <= chosen, chosen <= 256, chosen * HEADS * padded <= SCORES),
    )
    actual, ld, maximum = z.Ints("actual_rows stride padded_limit")
    check(
        "score allocation by tile and stride",
        [1 <= actual, actual <= tile, 1 <= ld, ld <= maximum, tile * HEADS * maximum <= SCORES],
        actual * HEADS * ld <= SCORES,
    )
    rows = small(t - u, tile)
    batch = [*ROW, 1 <= tile, tile <= 256, between(u, 0, t)]
    # Initially u=0. Each step hands exactly the unprocessed suffix to
    # u+tile, or reaches t in a final shorter batch.
    check(
        "tile partition",
        batch,
        z.And(
            0 < rows,
            rows <= tile,
            u + rows == small(u + tile, t),
            z.Implies(u <= j, z.Xor(between(j, u, u + rows), u + tile <= j)),
            z.Implies(u + tile < t, between(t - u - tile, 1, t - u)),
        ),
    )
    for local in (False, True):
        past = PAST if local else p
        start = past + u
        skip = large(0, start + 1 - WIDTH) if local else 0
        n = start + rows - skip
        bound = z.IntVal(WIDTH + 256) if local else past + t
        capacity = ceildiv(bound, 16) * 16
        end = start - skip + (j - u) + 1
        first = large(0, end - WIDTH) if local else 0
        for narrow in (False, True):
            materialized = z.Or(local, z.Not(STREAMING))
            domain = [*batch, between(j, u, u + rows), (t <= 16) == narrow, materialized]
            stride = ceildiv(small(n, WIDTH) if local and narrow else n, 16) * 16
            offset = first if narrow else 0
            left, right = first - offset, end - offset
            col = k - (p - past + skip + offset)
            # Batch and its logical end are frozen before the aligned GEMMs.
            pad = z.And(local, not narrow, n == SWA_PAD, skip + stride <= past + t)
            gemm_n = z.If(pad, stride, n)
            selected = z.And(between(col, 0, stride), offset + col < gemm_n, between(col, left, right))
            check(
                f"Batch mask, local={local}, narrow={narrow}",
                domain,
                z.And(
                    0 <= skip,
                    n <= gemm_n,
                    skip + gemm_n <= past + t,
                    gemm_n <= bound,
                    z.Implies(not narrow, gemm_n <= stride),
                    z.Implies(local, ceildiv(stride, STRIPE) == 1),
                    z.Implies(pad, z.And(local, not narrow, u + rows < t)),
                    bound <= CAP,
                    stride <= capacity,
                    stride % 16 == 0,
                    stride <= CAP,
                    0 <= left,
                    left < right,
                    right <= stride,
                    offset + right <= n,
                    selected == visible(local),
                ),
            )
            if narrow:
                check(
                    f"decode and single-row key order, local={local}",
                    domain,
                    z.And(
                        left == 0,
                        right == (small(p + j + 1, WINDOW) if local else p + j + 1),
                        p - past + skip + offset == p + j + 1 - right,
                    ),
                )
            if local and not narrow:
                extra = p - past + skip + n
                check(
                    "wide SWA aligned GEMM uses the next prepared row",
                    [*domain, pad],
                    z.And(
                        rows == 256,
                        n == 2303,
                        gemm_n == 2304,
                        extra == p + u + rows,
                        between(extra, p, p + t),
                        skip + gemm_n <= chunk + WINDOW,
                        right <= n,
                        z.Implies(k == extra, z.And(z.Not(selected), z.Not(visible(True)))),
                    ),
                )
                check(
                    "SWA padding is disabled at the final tile",
                    domain,
                    pad == z.And(start >= 2047, rows == 256, u + rows < t),
                )
                check(
                    "ignoring SWA skip when testing available KV",
                    [*domain, p == 2047, t == 512, tile == 256, u == 256, j == 511, n == SWA_PAD],
                    z.Implies(stride <= past + t, skip + stride <= past + t),
                    mutant=True,
                )
                check(
                    "extending the SWA mask with the aligned GEMM",
                    [*domain, pad, p == 2047, t == 257, tile == 256, u == 0, j == 255, k == extra],
                    between(col, left, right + gemm_n - n) == visible(True),
                    mutant=True,
                )
                check(
                    "off-by-one mask",
                    [*domain, u == 0, t == 17, tile == 256],
                    z.And(between(col, 0, stride), between(col, left - 1, right)) == visible(local),
                    mutant=True,
                )


def shared_buffers():
    # Offsets in BF16 elements. Hidden is consumed before the Q/K/V
    # views become live; activation starts after the ring stores.
    q = chunk * A
    sk = q + chunk * A
    sv = sk + (chunk + WINDOW) * DIM
    hidden = chunk * (F - H)
    active = (PAST + t) * DIM
    check(
        "target activation, Q and SWA scratch views",
        STEP,
        z.And(
            t * A <= q,
            q + t * A <= sk,
            sk + active <= sv,
            sv + active <= chunk * F,
            hidden >= 0,
            hidden + t * H <= chunk * F,
            chunk * F * 2 < 2**31,
        ),
    )
    # Draft branch has its own shorter lifetime; Q and the temporary K/V
    # remain distinct from the convolution coefficients and LSE.
    kv = (WINDOW + DW) * DK
    dkey = DW * F
    dvalue = dkey + kv
    coeff = dvalue + kv
    lse = coeff + 2 * DC * DW
    check(
        "draft scratch, coefficients, LSE and query",
        [*STEP, chunk >= 2048, t <= DW],
        z.And(
            t * F <= dkey,
            dkey + (PAST + t) * DK <= dvalue,
            dvalue + (PAST + t) * DK <= coeff,
            coeff % 2 == 0,
            coeff + 2 * DC * t <= lse,
            lse + 2 * 128 * HEADS <= q,
            q + t * A <= hidden,
        ),
    )
    # Projection, MLP intermediates and TP partials reuse the FP32 base.
    # Only a narrow vocabulary projection is live alongside packed scores.
    rpc, out = z.Bool("rpc"), z.Int("out")
    max_rows = z.If(rpc, DW, 128)
    scratch = DW * (V // 4)
    capacity = large(chunk * 2 * F, scratch + max_rows * V)
    check(
        "projection and scores workspace",
        [*STEP, 0 <= out, out <= t, out <= max_rows],
        z.And(
            t * H <= capacity,
            t * G <= capacity,
            t * 2 * F <= capacity,
            z.Implies(out <= DW, out * (V // 4) <= scratch),
            scratch + out * V <= capacity,
            capacity * 4 < 2**31,
        ),
    )
    # Draft phases run between target steps. Only the lower FP32 p prefix
    # may coexist with draft state, including the 2048-row FC sum.
    dx = chunk * H
    check(
        "draft FP32 state after FC, KV, proposal projections and scores",
        [*STEP, chunk >= WINDOW, t <= WINDOW],
        z.And(
            t * H <= dx,
            t * 2 * DK <= dx,
            DW * 2 * F <= dx,
            DW * A <= dx,
            scratch + DW * V <= dx,
            dx + t * H <= capacity,
            dx + DW * H <= capacity,
        ),
    )
    # During a vision RPC, permutation indices occupy two BF16 slots each.
    # The final RMS writes x only after the last read of the permutation.
    # The projection buffer is idle throughout each attention call. The
    # per-row addressing and overlapping last tile are checked in formal/vision.
    keys = z.Int("vision_keys")
    check(
        "dense and tiled vision scores fit the text projection buffer",
        [*STEP, chunk >= 4096, between(keys, 4, 16385), keys % 4 == 0],
        z.And(
            16 * VISION_DENSE * VISION_DENSE * 2 <= capacity * 4,
            16 * VISION_TILE * keys * 2 <= capacity * 4,
        ),
    )
    patches, total = z.Ints("vision_patches packed")
    cells = patches / 4
    linear = large(patches, small(total, VISION_FULL))
    check(
        "vision BF16 state, permutation, angles and final projection",
        [
            *STEP,
            chunk >= 4096,
            between(patches, 4, 16385),
            patches % 4 == 0,
            patches <= total,
            total <= CAP * 4,
            total % 4 == 0,
        ],
        z.And(
            (patches * VISION_DIM) % 2 == 0,
            patches * (VISION_DIM + 2 + 96) <= chunk * H,
            patches * 1176 <= patches * VISION_DIM,
            patches * VISION_DIM <= linear * VISION_DIM,
            2 * linear * VISION_DIM <= 2 * chunk * H,
            linear / 4 * H <= 2 * chunk * H,
            cells * H <= chunk * H,
            cells * H * 2 < 2**31,
        ),
    )
    first, length = z.Ints("image_start image_rows")
    begin, end = large(p, first), small(p + t, first + length)
    check(
        "BF16 media copy, source and destination row bounds",
        [*STEP, 0 <= first, 0 < length, length <= 4096, first + length <= cap, end > begin],
        z.And(
            begin >= p,
            begin >= first,
            (begin - p + end - begin) * H <= chunk * H,
            (begin - first + end - begin) * H <= length * H,
            (end - begin) * H * 2 < 2**31,
        ),
    )


def split_size(n):
    return z.If(n <= 8192, 128, z.If(n <= 65536, 512, 2048))


def long_denominator():
    # gridDim.y counts aligned 4096-key stripes. The order in which CUDA
    # schedules the CTAs is immaterial: only the logical indices matter.
    ld = ceildiv(p + t, 16) * 16
    count = ceildiv(ld, STRIPE)
    y, thread, i, h = z.Ints("grid_y thread iteration head")
    domain = [*ROW, p >= LONG, t <= 256, between(h, 0, HEADS)]
    iterations = STRIPE // (THREADS * LANES)
    row = j * HEADS + h

    def reverse(x):
        return count - SUM_BIAS - x

    segment = reverse(y)
    key = segment * STRIPE + (i * THREADS + thread) * LANES
    written = row * count + segment
    check(
        "long sum launch inverse, whole packs and logical merge lane",
        [*domain, between(y, 0, count), between(i, 0, iterations), between(thread, 0, THREADS)],
        z.And(
            count == ceildiv(p + t, STRIPE),
            count <= THREADS,
            between(segment, 0, count),
            reverse(segment) == y,
            segment == key / STRIPE,
            # merge_stats reads part[row * count + threadIdx.x] for
            # threadIdx.x in [0, count), independently of launch order.
            written == row * count + key / STRIPE,
            key % LANES == 0,
            z.Implies(key < ld, key + LANES <= ld),
            key % STRIPE / LANES == i * THREADS + thread,
        ),
    )
    # Invert each logical column, including the final aligned padding.
    pack = k % STRIPE / LANES
    launch = reverse(k / STRIPE)
    recovered = reverse(launch) * STRIPE + (pack / THREADS * THREADS + pack % THREADS) * LANES
    check(
        "long sum covers every score in its original reduction position",
        [*domain, between(k, 0, ld)],
        z.And(
            between(launch, 0, count),
            between(pack / THREADS, 0, iterations),
            recovered + k % LANES == k,
            reverse(launch) == k / STRIPE,
        ),
    )
    check(
        "writing the denominator by launch index reverses merge inputs",
        [*domain, p == LONG, t == 1, j == 0, h == 0, y == 0],
        row * count + y == written,
        mutant=True,
    )


def long_fragment(tile, name, rows, cols, cta, wx, my):
    # Invert score_tile's BF16 pairs and value_tile's FP32 store16.
    # The cardinality equality rules out a second writer for any element.
    r, col = z.Ints("fragment_row column")
    mx = cols // wx // 16
    warp = r / (16 * my) * wx + col / (16 * mx)
    i, j = r / 16 % my, col / 16 % mx
    lane = r % 8 * 4 + col % 8 / 2
    pair = r % 16 / 8 + col % 16 / 8 * 2
    y, x = warp / wx * my * 16, warp % wx * mx * 16
    check(
        f"long {tile} {name} warp, fragment and pair inverse",
        [between(r, 0, rows), between(col, 0, cols)],
        z.And(
            rows * cols == cta * my * mx * 4 * 2,
            between(warp, 0, cta // 32),
            between(i, 0, my),
            between(j, 0, mx),
            between(lane, 0, 32),
            between(pair, 0, 4),
            y + i * 16 + lane / 4 + pair % 2 * 8 == r,
            x + j * 16 + lane % 4 * 2 + pair / 2 * 8 + col % 2 == col,
        ),
    )


def long_panels(tile, cta, keys, step, pv_rows, pv_step):
    # Reconstruct every 16-byte producer vector and the corresponding
    # ldmatrix source lane. packed_vectors proves the address XOR separately.
    pad = 8 if tile == 128 else 0
    index = z.Int("vector")
    for name, rows, width in (
        ("QK", tile + keys, step),
        ("P", pv_rows, pv_step),
        ("V", pv_step, DIM),
    ):
        pitch = width + pad
        vectors = rows * width // LANES
        r, col = index / (width // LANES), index % (width // LANES) * LANES
        lane = r % 16 + col % 16 / LANES * 16
        at = r * pitch + col
        check(
            f"long {tile} {name} shared panel",
            [between(index, 0, vectors)],
            z.And(
                vectors % cta == 0,
                index / cta < vectors // cta,
                index / cta * cta + index % cta == index,
                between(r, 0, rows),
                col + LANES <= width,
                at % LANES == 0,
                at + LANES <= rows * pitch,
                r / 16 * 16 + lane % 16 == r,
                col / 16 * 16 + lane / 16 * LANES == col,
                lane % 8 == r % 8,
                # Packed arrays lie within the two proved pitch domains.
                pad == 8 or (rows <= 128 and width in (64, DIM)),
            ),
        )
    # Score fragments reuse QK storage with an independent padded pitch.
    # A warp must not split a 16-head group when inactive warps exit.
    r, col = index / (keys // LANES), index % (keys // LANES) * LANES
    first = (index / 32 * 32) / (keys // LANES)
    last = (index / 32 * 32 + 31) / (keys // LANES)
    check(
        f"long {tile} score reuse and whole-warp peak shuffle",
        [between(index, 0, tile * keys // LANES)],
        z.And(
            tile * keys // LANES % cta == 0,
            (tile + keys) * (step + pad) >= tile * (keys + 8),
            r * (keys + 8) + col + LANES <= tile * (keys + 8),
            first / HEADS == last / HEADS,
            32 % (keys // LANES) == 0,
        ),
    )


def long_attention():
    # Global sub-batch: p is Batch::past, t is Batch::rows. Even a wide
    # prefill may have a final batch of fewer than 17 query positions.
    n = p + t
    ld = ceildiv(n, 16) * 16
    m = t * HEADS
    h = z.Int("head")
    row = j * HEADS + h
    end = p + row / HEADS + 1
    score_pack = (k / LANES) * LANES
    # A short batch spanning LONG remains on the original path, which
    # splits by each row's length. A long batch splits by its first row.
    used = z.If(p >= LONG, split_size(p + 1), split_size(end))
    check(
        "decode PV split across long dispatch",
        [*ROW, t <= DW, between(h, 0, HEADS)],
        z.And(used == split_size(p + j + 1), z.Implies(p >= LONG, used == 2048)),
    )
    check(
        "early dispatch loses a PV split",
        [*ROW, p == LONG - 1, t == 2, j == 1, k == p + j],
        k / split_size(p + 1) < ceildiv(p + j + 1, split_size(p + j + 1)),
        mutant=True,
    )

    for narrow, keys, split, step in ((True, 64, 2048, 64), (False, 128, STRIPE, 32)):
        mode = "narrow" if narrow else "wide"
        batch = [*ROW, p >= LONG, t <= (DW if narrow else 256), between(h, 0, HEADS)]
        parts = ceildiv(n, split)
        nt = ceildiv(n, keys)
        segments = ceildiv(ld, STRIPE)
        # Peaks, sums, then PV partials reuse the same prefix. The float2
        # statistics start after that entire prefix and stay live during PV.
        check(
            f"long {mode} live workspace",
            [*batch, m * ld <= SCORES],
            z.And(
                nt <= parts * DIM,
                segments <= parts * DIM,
                segments <= THREADS,
                m * (parts * DIM + 2) * 4 <= WORKSPACE - 2 * SCORES,
                nt <= 65535,
                parts <= 65535,
            ),
        )
        shapes = ((16, t == 1), (32, t == 2), (64, t >= 3)) if narrow else ((128, True),)
        for shape, eligible in shapes:
            cta, columns, qstep, wy, pv_rows, pv_step, wc, my = long_shape(shape)
            long_fragment(shape, "QK", shape, columns, cta, cta // 32 // wy, shape // wy // 16)
            long_fragment(shape, "PV", pv_rows, DIM, cta, wc, my)
            long_panels(shape, cta, columns, qstep, pv_rows, pv_step)
            row0 = row / pv_rows * pv_rows
            y = (row % pv_rows) / (my * 16) * my * 16
            i = ((row % pv_rows) / 16) % my
            query = (row0 + y) / HEADS + i
            check(
                f"long {shape} head groups",
                [*batch, eligible],
                z.And(
                    columns == keys,
                    qstep == 64,
                    pv_step == step,
                    row / shape < ceildiv(m, shape),
                    row / pv_rows < ceildiv(m, pv_rows),
                    y / (my * 16) * wc + wc <= cta // 32,
                    query == j,
                    row0 + y + 16 * i + h == row,
                ),
            )
            if shape == 32:
                w = z.Int("warp")
                check(
                    "long 32-row PV assigning two row fragments per warp",
                    [between(w, 0, cta // 32), w == 4],
                    w / wc * 2 * 16 < pv_rows,
                    mutant=True,
                )
        selected = z.And(between(k, 0, ld), score_pack + k % LANES < end)
        check(
            f"long {mode} causal and padding",
            batch,
            z.And(
                selected == visible(False),
                ld <= nt * keys,
                z.Implies(
                    between(k, 0, ld), z.And(score_pack + LANES <= ld, k / keys < nt, k / STRIPE < segments)
                ),
            ),
        )
        part = k / split
        key = k / step * step
        mma = key + (k % step) / 16 * 16
        merged = ceildiv(end, split_size(end)) if narrow else parts
        check(
            f"long {mode} PV split, tail and merge",
            [*batch, visible(False)],
            z.And(
                merged <= parts,
                part < merged,
                part * split <= key,
                key < small((part + 1) * split, n),
                mma < end,
                mma + k % 16 == k,
                k < n,
                score_pack + LANES <= ld,
            ),
        )


def attention_storage():
    ld, m, n, x = z.Ints("stride packed_rows length column")
    segments = ceildiv(ld, STRIPE)
    legal = [1 <= m, m <= 256 * HEADS, 1 <= ld, ld <= CAP, ld % 16 == 0, m * ld <= SCORES]
    space = WORKSPACE - SCORES * 2
    check(
        "score, statistics and wide PV workspace",
        legal,
        z.And(
            segments <= THREADS,
            m * (segments + 2) * 4 <= space,
            m * segments * DIM * 4 <= space,
            WORKSPACE <= (V // 4) * H * 2,
        ),
    )
    lo, hi = z.Ints("begin end")
    stripe = x / STRIPE
    pack = (x % STRIPE) / LANES
    step, thread = pack / THREADS, pack % THREADS
    off = stripe * STRIPE + (step * THREADS + thread) * LANES
    whole = z.And(off + LANES <= hi, off + LANES > lo)
    tail = z.And(off < hi, off + LANES > hi, off + x % LANES < hi)
    reads = z.Or(whole, tail)
    active = z.And(off < hi, off + LANES > lo)
    check(
        "softmax stripe and Pack coverage",
        [*legal, between(x, 0, ld), 0 <= lo, lo < hi, hi <= ld],
        z.And(
            stripe < segments,
            step < STRIPE // (THREADS * LANES),
            off + x % LANES == x,
            off + LANES <= ld,
            # The wide SWA specialization skips a whole disjoint pack.
            z.Implies(between(x, lo, hi), z.And(active, reads)),
            z.Implies(reads, x < hi),
        ),
    )
    # SkipEmpty is confined to the one-stripe wide SWA launch. A skipped
    # vector has no active lanes; the dense PV operand still gets all zeros.
    one = [*legal, segments == 1, between(x, 0, ld), 0 <= lo, lo < hi, hi <= ld]
    check(
        "SWA skips exactly disjoint packs",
        one,
        z.And(
            active == z.Or(*(between(off + i, lo, hi) for i in range(LANES))),
            z.Implies(z.Not(active), z.And(z.Not(reads), off < ld, off + LANES <= ld)),
        ),
    )
    check(
        "skipping a partially visible SWA pack",
        [*one, ld == 2064, lo == 1, hi == 2049, x == 1],
        z.Implies(between(x, lo, hi), z.And(off >= lo, off + LANES <= hi)),
        mutant=True,
    )
    # Dot and PV enumerate the same columns. The inverse map includes the
    # partial tile staged through load_kv and the row-specific split size.
    h = z.Int("head")
    columns = [1 <= n, n <= CAP, between(x, 0, n), between(h, 0, HEADS)]
    block, warp = x / 64, x % 64 / 16
    key = (block * 4 + warp) * 16
    lane = h * 2 + (x % 16) / LANES
    check(
        "decode QK grouped heads and tail",
        [*columns, n <= ld, ld <= CAP, ld % 16 == 0],
        z.And(
            block < ceildiv(ld, 64),
            warp < 4,
            lane < 32,
            lane / 2 == h,
            key + 16 <= ld,
            key + lane % 2 * LANES + x % LANES == x,
            key < n,
            x % 16 < n - key,
        ),
    )
    split = split_size(n)
    begin = x / split * split
    tile = begin + ((x - begin) / 16) * 16
    parts = ceildiv(n, split)
    check(
        "decode PV split and merge",
        columns,
        z.And(
            x / split < parts,
            begin <= tile,
            tile < small(begin + split, n),
            tile + x % 16 == x,
            x % 16 < n - tile,
            parts * 16 * HEADS * DIM * 4 <= space,
        ),
    )
    full, tail = n / STRIPE, n % STRIPE
    check(
        "prefill PV full stripes and tail",
        columns,
        z.And(
            stripe < ceildiv(n, STRIPE),
            ceildiv(n, STRIPE) == ceildiv(ceildiv(n, 16) * 16, STRIPE),
            z.Or(stripe < full, z.And(stripe == full, x % STRIPE < tail)),
        ),
    )


def packed_vectors(pitch):
    # panel() permutes BF16 column offsets. load16() instead XORs an
    # absolute 32-bit shared byte address. Covers both ldmatrix variants.
    base, r, col = z.BitVecs("shared_base vector_row vector_col", 32)
    bounds = [
        z.URem(base, SM_ALIGN) == 0,
        z.ULE(base, 2**32 - 128 * pitch * 2),
        z.ULT(r, 128),
        z.ULT(col, pitch),
        z.URem(col, LANES) == 0,
    ]
    dst = col ^ ((r & STORE_MASK) * LANES)
    written = base + 2 * (r * pitch + dst)
    element = z.BitVec("element", 32)
    physical = z.LShR(written + 2 * element - base, 1)
    row = z.UDiv(physical, pitch)
    decoded = z.URem(physical, pitch) ^ ((row & STORE_MASK) * LANES)
    check(
        f"packed pitch {pitch} vector inverse and 64-column isolation",
        [*bounds, z.ULT(element, LANES)],
        z.And(
            row == r,
            decoded == col + element,
            z.ULE(dst + LANES, pitch),
            z.LShR(dst, 6) == z.LShR(col, 6),
            z.URem(written, 16) == 0,
        ),
    )
    # In each 16x16 tile, lanes 0..15 and 16..31 carry its left
    # and right eight-element vectors, respectively.
    y, x = r & ~15, col & ~15
    lane = (r & 15) + z.LShR(col & 15, 3) * 16
    dense = base + 2 * ((y + (lane & 15)) * pitch + x + z.LShR(lane, 4) * LANES)
    loaded = dense ^ ((lane & LOAD_MASK) << LOAD_SHIFT)
    check(f"packed pitch {pitch} load16 matches store", bounds, z.And(z.ULT(lane, 32), loaded == written))
    check(
        f"omitting packed pitch {pitch} load address XOR",
        [*bounds, base == 0, r == 1, col == 0],
        dense == written,
        mutant=True,
    )


def stripe_dispatch(domain, history, n, m, segments, packed):
    # Full=true and Full=false are distinct launches with independent
    # blockIdx.y values. The tail can straddle one more stripe boundary.
    full = history / STRIPE
    tail = segments - full
    check(
        "streaming nonempty grids and split boundary",
        domain,
        z.And(
            full >= 1,
            full < segments,
            segments <= THREADS,
            1 <= tail,
            tail <= 2,
            full * STRIPE <= history,
            history < (full + 1) * STRIPE,
        ),
    )
    y, part, channel = z.Ints("grid_y part channel")
    launch = z.Bool("full_history")
    split = y + z.If(launch, 0, full)
    lo = split * STRIPE
    hi = z.If(launch, lo + STRIPE, small(lo + STRIPE, n))
    check(
        "streaming disjoint grids and contiguous key intervals",
        [*domain, between(y, 0, z.If(launch, full, tail))],
        z.And(
            between(split, 0, segments),
            (split < full) == launch,
            z.If(split < full, split, split - full) == y,
            lo < hi,
            hi == z.If(split + 1 == segments, n, (split + 1) * STRIPE),
            z.Implies(launch, z.And(hi <= history, hi <= p + j, hi <= n)),
        ),
    )
    # Invert the launch map for any global split, and check both
    # [head_row,split] and [split,head_row,channel] addressing.
    first = part < full
    local = z.If(first, part, part - full)
    dest = local + z.If(first, 0, full)
    pv = (dest * m + packed) * DIM + channel
    partial = packed * segments + dest
    check(
        "streaming split inverse, peak, sum and PV merge",
        [*domain, between(part, 0, segments), between(channel, 0, DIM)],
        z.And(
            between(local, 0, z.If(first, full, tail)),
            dest == part,
            partial == packed * segments + part,
            partial < m * segments,
            pv == part * (m * DIM) + packed * DIM + channel,
            pv < m * segments * DIM,
        ),
    )
    check(
        "rounding partial history up exposes a future key",
        [*domain, p == 3 * STRIPE - 2, t == 256, j == 0, k == p + 1],
        z.Implies(k / STRIPE < ceildiv(history, STRIPE), visible(False)),
        mutant=True,
    )
    wrong = [*domain, p == 2 * STRIPE, t == 256, j == 0, packed == 1, part == full]
    check("omitting tail split offset", wrong, local == part, mutant=True)
    check(
        "using launch-local width for peak/sum",
        wrong,
        packed * tail + dest == packed * segments + part,
        mutant=True,
    )


def streaming_prefill():
    # Native prefill recomputes each score for the peak, denominator and
    # output. The two output launch shapes must agree on all key positions.
    h = z.Int("head")
    check(
        "global streaming dispatch thresholds",
        STEP,
        z.And(STREAMING == z.And(p >= 8192, t >= z.If(p < 65536, 256, 64)), z.Implies(STREAMING, t > DW)),
    )
    domain = [*ROW, STREAMING, between(h, 0, HEADS)]
    near = p + t <= TILE_LIMIT
    u = z.If(near, j / TILE_NEAR * TILE_NEAR, j / TILE_FAR * TILE_FAR)
    rows = small(t - u, z.If(near, TILE_NEAR, TILE_FAR))
    n = p + u + rows
    m = rows * HEADS
    segments = ceildiv(ceildiv(n, 16) * 16, STRIPE)
    packed = (j - u) * HEADS + h
    check(
        "streaming prefill batches and statistics",
        domain,
        z.And(
            u <= j,
            j < u + rows,
            u + rows <= t,
            between(packed, 0, m),
            segments == ceildiv(n, STRIPE),
            1 <= segments,
            segments <= THREADS,
            m * segments * DIM % 2 == 0,
            m * (segments * DIM + 2) * 4 <= WORKSPACE,
        ),
    )
    batch_index = z.Int("batch_index")
    for condition, width, count in ((near, 512, 64), (z.Not(near), 128, 256)):
        first = batch_index * width
        last = small(first + width, t)
        batches = ceildiv(t, width)
        check(
            f"streaming {width}-query batch partition",
            [*domain, condition, between(batch_index, 0, batches)],
            z.And(
                first < last,
                last == z.If(batch_index + 1 == batches, t, (batch_index + 1) * width),
                between(j, first, last) == (u == first),
            ),
        )
        check(
            f"streaming {width}-query workspace",
            [*domain, condition],
            z.And(
                rows <= width,
                segments <= count,
                m * (segments * DIM + 2) * 4 <= width * HEADS * (count * DIM + 2) * 4,
            ),
        )
    check(
        "using the wide query tile at maximum context",
        [*domain, p + t == CAP, t == TILE_NEAR, j == 0],
        TILE_NEAR * HEADS * (ceildiv(p + t, STRIPE) * DIM + 2) * 4 <= WORKSPACE,
        mutant=True,
    )
    history = p + u
    stripe_dispatch(domain, history, n, m, segments, packed)

    # The query batch width is chosen by the whole input chunk. The PV
    # dispatch uses this batch's own (16-aligned) number of key stripes.
    short_pv = segments <= VALUE_LIMIT
    check(
        "streaming PV dispatch by batch endpoint",
        domain,
        z.And(
            short_pv == (n <= 262144),
            z.Implies(near, short_pv),
            z.Implies(z.Not(short_pv), rows <= 128),
            z.If(short_pv, VALUE_ROWS, VALUE_FAR_ROWS) == z.If(n <= 262144, 64, 128),
            z.If(short_pv, VALUE_STEP, VALUE_FAR_STEP) == z.If(n <= 262144, 32, 16),
        ),
    )
    check(
        "dispatching PV by the whole chunk changes the first tile",
        [*domain, p == 262016, t == 129, j == 0],
        short_pv == near,
        mutant=True,
    )
    for mode, group, step, planes, condition in (
        ("peak/sum", STAT_ROWS, STAT_STEP, 1, True),
        ("PV 64x32", VALUE_ROWS, VALUE_STEP, 2, short_pv),
        ("PV 128x16", VALUE_FAR_ROWS, VALUE_FAR_STEP, 2, z.Not(short_pv)),
    ):
        active = [*domain, condition]
        block = packed / group
        warp = packed % group / HEADS
        row = block * group + warp * HEADS
        end = p + u + row / HEADS + 1
        check(
            f"streaming {mode} heads",
            active,
            z.And(
                block < ceildiv(m, group),
                warp < 2 * group // 32,
                row + h == packed,
                row + HEADS <= m,
                end == p + j + 1,
            ),
        )
        # Remaining rows in a partial CTA are whole inactive warps.
        # They never publish a partial or read a valid row's statistics.
        bx, w = z.Ints("grid_x warp")
        first = bx * group + w * HEADS
        check(
            f"streaming {mode} tail CTA head guard",
            [*active, between(bx, 0, ceildiv(m, group)), between(w, 0, 2 * group // 32)],
            z.And((first < m) == (first + HEADS <= m), (first + h < m) == (first < m)),
        )
        # Reconstruct the two adjacent keys of a register pair. This
        # also covers padded keys in a final, incomplete panel.
        split = k / STRIPE
        key0 = split * STRIPE
        panel = (k - key0) / step
        key = key0 + panel * step
        tile = key + (k % step) / 16 * 16
        lane = (h % 8) * 4 + (k % 8) / 2
        pair_index = h / 8 + (k % 16) / 8 * 2
        pair = tile + (lane % 4) * 2 + (pair_index / 2) * 8
        full = split < history / STRIPE
        stop = z.If(full, key0 + STRIPE, small(key0 + STRIPE, n))
        visited = z.And(between(split, 0, segments), key < stop)
        applies = z.And(visited, z.Or(full, tile < end) if planes == 2 else True)
        check(
            f"streaming {mode} register pairs",
            [between(h, 0, HEADS)],
            z.And(
                lane < 32,
                pair_index < 4,
                lane / 4 + 8 * (pair_index % 2) == h,
                pair + k % 2 == k,
            ),
        )
        # Substitute the proved register-key and query-row identities.
        cutoff = p + j + 1
        selected = z.And(
            visited,
            z.Or(full, tile < cutoff) if planes == 2 else True,
            z.Or(full, key + step <= cutoff, k < cutoff),
        )
        check(
            f"streaming {mode} causal mask and tail",
            active,
            z.And(
                selected == visible(False),
                z.Implies(z.And(visited, full), z.And(key + step <= n, key + step <= cutoff)),
                z.Implies(between(k, 0, n), z.And(visited, key <= k, k < key + step)),
                # Grouping one, two or four adjacent MMA fragments must
                # preserve the 16-key order and the cut at each stripe.
                tile == k / 16 * 16,
                z.Implies(visited, z.And(key0 <= tile, tile + 16 <= key0 + STRIPE)),
            ),
        )
        if planes == 2:
            trigger = PREFILL_START if step == VALUE_STEP else 262144
            check(
                f"streaming {mode} missing upper-key mask",
                [*active, p == trigger, t == PREFILL_MIN, j == 0, k == p + 1],
                z.And(applies, pair < end) == visible(False),
                mutant=True,
            )
        # Each iteration consumes one double-buffered panel. A prefetch
        # targets the other buffer, which becomes current on the next step.
        cursor = panel % 2
        width = planes * step
        sm_rows = max(group, 2 * width)
        check(
            f"streaming {mode} double buffer",
            [*active, visited],
            z.And(
                (panel + 1) % 2 == 1 - cursor,
                cursor != 1 - cursor,
                (cursor + 1) * width <= sm_rows,
                2 * width <= sm_rows,
                sm_rows == 128,
                sm_rows * DIM * 2 == 32768,
                z.Implies(panel == 0, cursor == 0),
                z.Implies(panel > 0, z.And(key - step >= key0, cursor == 1 - (panel - 1) % 2)),
            ),
        )
        if planes == 2 and step == VALUE_FAR_STEP:
            # Reusing the 32-key V offset on a 16-key panel would start
            # reading K in the next buffer instead of V in this one.
            check(
                "streaming far PV reads V at the short-panel offset",
                [*active, p == 262144, t == 64, j == 0, k == 0, visited],
                between(cursor * width + VALUE_STEP, cursor * width + step, (cursor + 1) * width),
                mutant=True,
            )
        # panel() stages Q once, then K and (only in the output pass) V.
        # Copy indices count eight BF16s. Invalid source rows are zero-filled.
        for tag, count, base, bound in (("Q", group, block * group, m), ("KV", step, key, n)):
            index = z.Int("vector")
            cta = 2 * group
            d = DIM // LANES
            r, col = index / d, index % d * LANES
            valid = z.Or(full if tag == "KV" else False, base + r < bound)
            off = z.If(valid, base + r, 0) * DIM + col
            plane = z.Int("plane")
            start = 0 if tag == "Q" else cursor * width
            dest = start + plane * count + r
            # Invert the panel's linear producer index to find the
            # ldmatrix lane and fragment. K and V use the same addresses
            # relative to their own plane, including the transposed load.
            load_lane = r % 16 + (col % 16) / LANES * 16
            load_row = start + plane * count + r / 16 * 16 + load_lane % 16
            load_col = col / 16 * 16 + (load_lane / 16) * LANES
            check(
                f"streaming {mode} {tag} panel",
                [
                    *active,
                    visited,
                    between(index, 0, count * d),
                    between(plane, 0, 1 if tag == "Q" else planes),
                ],
                z.And(
                    count * d % cta == 0,
                    index / cta < count * d // cta,
                    index / cta * cta + index % cta == index,
                    valid == (base + r < bound),
                    0 <= off,
                    off + LANES <= bound * DIM,
                    col + LANES <= DIM,
                    between(dest, 0, sm_rows),
                    (dest - start) / count == plane,
                    (dest - start) % count == r,
                    between(load_lane, 0, 32),
                    between(r / 16, 0, count // 16),
                    between(col / 16, 0, DIM // 16),
                    load_row == dest,
                    load_col == col,
                    (dest * DIM + col) % LANES == 0,
                    # Every packed tile starts on a whole 16-row boundary;
                    # its local row has the low bits used by load16.
                    (dest - r) % 16 == 0,
                    dest % 8 == r % 8,
                    load_lane % 8 == r % 8,
                ),
            )


def draft_mask():
    # The only draft query tile is 64 x 64. Is_local causes masking
    # even in the kernel's non-causal main loop.
    nq, nk = t, PAST + t
    col = k - (p - PAST)
    first = large(0, nk - nq - 2047) / 64
    last = small((nk + 63) / 64, (64 + nk - nq + nq + 63) / 64)
    left = large(0, j + nk - nq - 2047)
    right = small(nk, j + 1 + nk - nq + nq)
    selected = z.And(between(col / 64, first, last), between(col, left, right))
    check(
        "draft context plus bidirectional proposal",
        [*ROW, 2 <= t, t <= DW],
        z.And(
            nq <= 64,
            selected == z.And(0 <= k, k > p + j - WINDOW, k < p + t),
            z.Implies(between(k, p, p + t), selected),
        ),
    )


def weight_switch():
    # The caller fences both streams and owns the whole prompt buffer.
    # Bound one copy into one rank's staging half and the reused FP32 space.
    rank, offset, n, size = z.Ints("delta_rank delta_offset delta_copy delta_record")
    half = chunk * H
    addr = rank * half
    check("disjoint host halves and in-bounds delta staging",
          [4096 <= chunk, chunk <= CHUNK, between(rank, 0, 2),
           0 < size, size <= 78 << 20, 0 <= offset, 0 < n, n <= half, offset + n <= size],
          z.And(addr + n <= 2 * half, z.Or(rank == 1, addr + n <= half),
                offset + n <= chunk * 2 * F * 4))
    for width in (G * H, H * A, 2 * F * H, H * F):
        check(f"unpacked matrix of {width} words fits wbuf", [], width <= (V // 4) * H)
    # This is the arithmetic after decoding, independently of the entropy code.
    coder, official = z.BitVecs("coder_bf16_bits official_bf16_bits", 16)
    delta = official - coder
    signed = z.SignExt(16, delta)
    plus = z.Extract(15, 0, z.ZeroExt(16, coder) + signed)
    minus = z.Extract(15, 0, z.ZeroExt(16, official) - signed)
    check("bidirectional BF16 word identity after exact delta decode", [],
          z.And(plus == official, minus == coder))
    check("wrong sign on reverse", [],
          z.Extract(15, 0, z.ZeroExt(16, official) + signed) == coder, mutant=True)


def main():
    verify_sources()
    weight_switch()
    print(f"Z3 {z.get_version_string()}")
    check("empty cache base case", [p == 0], z.And(z.Not(needed(p)), z.Not(between(k, 0, p))))
    copies()
    ring_step(RING)
    ring_step(WINDOW, draft=True)
    ring_step(WINDOW, mutant=True)
    global_step()
    decode_tail()
    prefix()
    media_prefix()
    stills.verify(check)
    checkpoint()
    draft_taps()
    prepared_rows()
    target_mask()
    shared_buffers()
    attention_storage()
    long_attention()
    long_denominator()
    for pitch in (64, DIM):
        packed_vectors(pitch)
    streaming_prefill()
    draft_mask()


if __name__ == "__main__":
    main()
