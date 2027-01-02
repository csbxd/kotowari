"""Pointwise image matching and restore authorization in src/slot.rs."""

import z3 as z
from cache_source import (
    CAP,
    LAYOUT_FIELDS,
    ORIGINAL_INDEX,
    PATCH_ELEMENT_BYTES,
    PATCH_SIZE,
)


def verify(check):
    # Different encodings may produce the same tower input. A nonnegative
    # label denotes the complete BF16 payload, -1 is Option::None. As in the
    # other media checks, equal digests identify equal data by assumption.
    start, old_start, length, at, cover = z.Ints("start old_start image_rows at cover")
    end = start + length
    old, new = z.Ints("old_data new_data")
    raw, known, video, prior_video = z.Bools("same_encoding known video prior_video")
    height, width, linear = z.Bools("same_height same_width same_linear_rows")
    flags = {
        "start": start == old_start,
        "h": height,
        "w": width,
        "video": video == prior_video,
        "linear_rows": linear,
    }
    layout = z.And(*(flags[name] for name in LAYOUT_FIELDS))
    expected = z.And(start == old_start, height, width, video == prior_video, linear)
    saved = z.If(known, old, -1)

    def matches(label, probe_at=None):
        content = z.And(label >= 0, label == saved)
        probe = False if probe_at is None else probe_at == start
        return z.And(layout, z.Or(raw, z.And(z.Not(video), z.Or(probe, content))))

    # Test one checkpoint or the live end. Only a complete live match can
    # extend the bound beyond the compatible prefill checkpoint schedule.
    # A mismatch in this item clips the result at its earlier start.
    use, variant, scale, key = z.Bools("cache_enabled same_model same_scale_bits same_cache_key")
    ids, plan, others = z.Ints("id_limit tile_limit other_media_limit")
    namespace = z.And(use, variant, scale, key)
    tail, resident = z.Bool("has_decode"), z.Int("resident_end")

    def covers(point, match):
        return z.And(
            point <= ids, point <= others,
            z.Or(match, z.And(point <= start, point <= old_start)),
        )

    def live_match(match):
        return z.And(tail, covers(resident, match))

    def eligible(point, match, scope=namespace):
        return z.And(
            scope,
            point > 0,
            point <= z.If(live_match(match), resident, plan),
            covers(point, match),
        )

    domain = [
        0 <= start,
        0 <= old_start,
        old_start < CAP,
        1 <= length,
        length <= 4096,
        end <= CAP,
        0 <= at,
        at <= CAP,
        0 <= cover,
        cover <= CAP,
        old >= 0,
        new >= 0,
        0 <= ids,
        ids <= CAP,
        0 <= plan,
        plan <= resident,
        1 <= resident,
        resident <= CAP,
        0 <= others,
        others <= CAP,
        z.Implies(known, z.Not(prior_video)),
        z.Implies(z.And(raw, expected), old == new),
    ]
    reached, success = z.Bools("reached decoded")
    inherit = z.And(use, reached, layout, raw)
    probe = matches(-1, start)
    # cover is a witness to any(...), or zero if there is no witness.
    decode = z.And(
        reached, layout, z.Not(raw), z.Not(prior_video), known, cover >= end, eligible(cover, probe)
    )
    compared = z.And(decode, success)
    current = z.If(inherit, saved, z.If(compared, new, -1))
    strict = matches(current)
    abort = z.And(decode, z.Not(success))
    restore = z.And(z.Not(abort), eligible(at, strict))
    crosses = z.Or(at > start, at > old_start)
    verified = z.And(z.Not(video), known, compared, old == new)

    check(
        "restore checks layout, namespace, tokens, schedule or live end and content",
        domain,
        z.Implies(
            restore,
            z.And(
                namespace,
                at <= ids,
                z.Or(at <= plan, live_match(strict)),
                at <= others,
                z.Implies(crosses, z.And(expected, old == new, z.Or(raw, verified))),
            ),
        ),
    )
    check(
        "unchanged encoding inherits optional digest without a probe decode",
        [*domain, inherit],
        z.And(current == saved, z.Not(decode), strict),
    )
    point = z.Int("probed_start")
    check(
        "probe relaxes only one still at its own start",
        [*domain, 0 <= point, point < CAP],
        z.And(
            z.Implies(
                z.And(matches(current, point), z.Not(strict)), z.And(expected, z.Not(video), point == start)
            ),
            z.Implies(z.Or(point < start, end <= point), matches(current, point) == strict),
        ),
    )
    check(
        "predecode needs a compatible covering checkpoint",
        [*domain, decode],
        z.And(
            expected,
            known,
            z.Not(video),
            z.Not(raw),
            namespace,
            cover >= end,
            cover <= ids,
            z.Or(cover <= plan, live_match(probe)),
            cover <= others,
        ),
    )
    # A subsequent item's predecode cannot invalidate an already matched
    # entry. Thus a covering witness remains eligible if later stills miss.
    check("filling a digest never retracts a prior exact match", domain, z.Implies(matches(-1), strict))
    check("probe failure cannot authorize any restore", [*domain, abort], z.Not(restore))
    check(
        "matching BF16 payload keeps the covering point eligible",
        [*domain, compared, old == new],
        z.And(eligible(cover, strict), current == saved),
    )
    check(
        "mismatch stages the new payload and excludes dependent cache points",
        [*domain, compared, old != new],
        z.And(current == new, z.Not(strict), z.Implies(restore, at <= start)),
    )
    check(
        "a speculative live match cannot survive a changed BF16 payload",
        [*domain, live_match(probe), compared, old != new],
        z.And(z.Not(live_match(strict)), z.Not(eligible(resident, strict))),
    )

    # Exact-encoding restore may land inside an image and must reload it
    # from the original start. With only a partial checkpoint, a changed
    # encoding cannot be predecoded or accepted on speculation.
    inside = [*domain, expected, start < at, at < end, eligible(at, True), cover == 0]
    check(
        "partial restore replays the original media interval",
        [*inside, raw],
        z.And(restore, z.Not(decode), z.Not(end <= at), start < at + 1),
    )
    check(
        "partial point alone cannot prove re-encoding",
        [*inside, z.Not(raw)],
        z.And(z.Not(decode), z.Not(restore)),
    )

    # take_if selects by the original enumerated index, even if the
    # restored prefix skipped several media items. Model one arbitrary
    # 16-bit word of every decoded item. Only the first mismatch is staged.
    skip, i, staged = z.Ints("skip_items index staged")
    words = z.Array("words", z.IntSort(), z.BitVecSort(16))
    idx = i if ORIGINAL_INDEX else i - skip
    take = idx == staged
    sent = z.If(take, words[staged], words[i])
    live = [0 <= skip, skip <= i, i <= staged, staged < CAP]
    check(
        "staged data remain paired to the original media index",
        live,
        z.And(idx == i, take == (i == staged), sent == words[i]),
    )

    wrong = [*domain, compared, old != new, start == 480, length == 72, at == 552, cover == at]
    check(
        "restoring directly from probe bound", wrong, z.Implies(eligible(at, probe), old == new), mutant=True
    )
    reduced = z.And(use, variant, scale)
    wrong_key = [
        *domain,
        start == 480,
        length == 72,
        cover == 552,
        at == cover,
        expected,
        known,
        reached,
        success,
        z.Not(raw),
        old == new,
        z.Not(key),
    ]
    check(
        "matching BF16 data cannot substitute for a cache key",
        wrong_key,
        z.Not(z.And(eligible(cover, probe, reduced), eligible(at, matches(new), reduced))),
        mutant=True,
    )
    # This is a local matcher mutation: a pair of newly initialized keys
    # need not correspond to any published checkpoint.
    check(
        "treating two absent patch digests as evidence",
        [
            *domain,
            expected,
            z.Not(raw),
            z.Not(video),
            z.Not(known),
            old != new,
            start == 480,
            length == 72,
            at == 0,
            cover == 0,
        ],
        z.Implies(current == saved, old == new),
        mutant=True,
    )
    check(
        "renumbering media after skipping the prefix",
        [*live, skip == 1, i == 1, staged == i],
        i - skip == staged,
        mutant=True,
    )
    patches = length * 4
    byte_count = patches * PATCH_SIZE * PATCH_ELEMENT_BYTES
    word = z.Int("word")
    check(
        "full BF16 payload size and offsets",
        [*domain, 0 <= word, word < patches * PATCH_SIZE],
        z.And(
            byte_count == patches * 14 * 14 * 3 * 2 * 2,
            2 * word + 2 <= byte_count,
            byte_count < 2**31,
            z.Implies(word == patches * PATCH_SIZE - 1, 2 * word + 2 == byte_count),
        ),
    )
