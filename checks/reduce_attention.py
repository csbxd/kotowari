"""Explain same-operand BF16 attention differences on one merged prefill.

python -m checks.reduce_attention CASE --device cuda:0 [--replay ISOLATED.json] [--layer 3]

No engine code is loaded. The observations retain the native mismatch counts.
Exit 0 means the specified alternative reductions reproduce every selected
context bit. Exit 1 leaves a residual. Exit 2 rejects invalid evidence.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from checks.compare_traces import LAYERS, read_manifest, require, sha, unique

BF = torch.bfloat16
HEADS, GROUP, DIM, WINDOW = 32, 16, 128, 2048


def tree(values):
    """Value at lane 0 after halving the shuffle offset on every step."""
    while values.shape[-1] > 1:
        lo, hi = values.chunk(2, -1)
        values = lo + hi
    return values


def denominator(x, threads, pack):
    """FP32 thread-local accumulation in address order, then warp and block trees."""
    n = x.shape[-1]
    require(x.dtype == torch.float32 and n > 0, "Expected nonempty FP32 weights")
    # Consume pack consecutive keys per thread per turn. Omit all-zero turns.
    step = threads * pack
    partial = None
    for turn in x.split(step, dim=-1):
        # Skip unused all-zero lanes until the tree, including on short prompts.
        groups = F.pad(turn, (0, -turn.shape[-1] % pack)).unflatten(-1, (-1, pack))
        if partial is None:
            partial = torch.zeros_like(groups[..., 0])
        for term in groups.unbind(-1):
            partial[..., : term.shape[-1]] += term
    partial = F.pad(partial, (0, threads - partial.shape[-1]))
    if threads <= 32:
        return tree(partial)
    return tree(tree(partial.unflatten(-1, (-1, 32))).squeeze(-1))


def aten_threads(n):
    return min(32, 1 << (n - 1).bit_length()) if n <= 2048 else 1024


def aten_sum(x):
    # ATen CUDA PersistentSoftmax for contiguous FP32 up to 2048 columns.
    # Beyond that, SoftMaxForwardReg uses 1024 threads up to our 4096 limit.
    return denominator(x, aten_threads(x.shape[-1]), 1)


def tiles(n, local):
    """Absolute query and KV intervals, including any masked GEMM padding."""
    for a in range(0, n, 256):
        b = min(a + 256, n)
        start = max(0, a + 1 - WINDOW) if local else 0
        stop = b + 1 if local and b - start == 2303 and b < n else b
        yield a, b, start, stop


def checked_mask(mask, n, local):
    require(mask.shape == (1, 1, n, n) and mask.dtype == BF, "Unexpected native mask")
    positions = torch.arange(n, device=mask.device)
    visible = positions[None] <= positions[:, None]
    if local:
        visible &= positions[None] > positions[:, None] - WINDOW
    # Independently reconstruct the engine's relative [begin, end) in each tile.
    tiled = torch.zeros_like(visible)
    for a, b, start, stop in tiles(n, local):
        end = positions[a:b, None] + 1 - start
        left = (end - WINDOW).clamp_min(0) if local else 0
        keys = positions[: stop - start]
        tiled[a:b, start:stop] = (left <= keys) & (keys < end)
    require(torch.equal(visible, tiled), "Tiled and absolute key sets disagree")
    expected = torch.zeros_like(mask[0, 0]).masked_fill(~visible, torch.finfo(BF).min)
    require(
        torch.equal(expected.view(torch.int16), mask[0, 0].view(torch.int16)),
        "Transformers and reconstructed key sets disagree",
    )
    return visible


def mismatch(a, b):
    require(a.dtype == b.dtype and a.shape == b.shape, "Shape or dtype mismatch")
    integer = {BF: torch.int16, torch.float32: torch.int32}[a.dtype]
    return a.view(integer) != b.view(integer)


def bits(x):
    width = x.element_size()
    value = int(x.view(torch.int16 if width == 2 else torch.int32))
    return f"{value & ((1 << (8 * width)) - 1):0{width * 2}x}"


def first(diff):
    return tuple(map(int, np.unravel_index(int(diff.flatten().byte().argmax()), diff.shape)))


def normalize(dot, mask, allowed, scale):
    """Verify the unmodified native FP32 normalization before changing its sum."""
    require(dot.dtype == BF and torch.isfinite(dot).all(), "Invalid BF16 QK")
    scaled = dot * scale
    require(not mismatch(scaled, (dot.float() * scale).to(BF)).any(), "BF16 scale differs")
    scores = scaled + mask
    # HF adds finfo.min. CUDA drops out-of-domain keys. Check for equal
    # numerators after the global max, including zeros, on these actual data.
    logits = scaled.float().masked_fill(~allowed, -torch.inf)
    terms = torch.exp(logits - logits.amax(-1, keepdim=True))
    logits = scores.float()
    hf_terms = torch.exp(logits - logits.amax(-1, keepdim=True))
    require(not mismatch(terms, hf_terms).any(), "Mask or exponentials changed")
    total = aten_sum(terms)
    probs = terms / total
    native = F.softmax(scores, dim=-1, dtype=torch.float32)
    require(
        torch.isfinite(probs).all() and not mismatch(probs, native).any(),
        "Explicit ATen sum did not reproduce native FP32 probabilities",
    )
    return scaled, terms, total, probs.to(BF)


def padded(x, m, n):
    """Row-major score storage with leading dimension a multiple of 16."""
    return x.new_empty((m, n + (-n % 16)))[:, :n]


def rank_dot(q, k):
    # The two rank-local GEMMs use one shared KV head and 16 query heads each.
    dots = []
    for rank, group in enumerate(q.split(GROUP, dim=1)):
        lhs = group.reshape(-1, DIM)
        rhs = k[:, rank].contiguous()
        score = padded(q, len(lhs), len(rhs))
        torch.mm(lhs, rhs.T, out=score)
        dots.append(score.view(len(q), GROUP, -1).transpose(0, 1))
    return torch.cat(dots)


def rank_value(probs, v):
    blocks = []
    for rank, group in enumerate(probs.split(GROUP)):
        # [head, query, key] -> the padded [query * head, key] operand.
        lhs = padded(probs, group.shape[1] * GROUP, len(v))
        lhs.copy_(group.transpose(0, 1).reshape_as(lhs))
        blocks.append(torch.mm(lhs, v[:, rank].contiguous()).view(-1, GROUP, DIM))
    return torch.cat(blocks, dim=1)


def narrow_kv(x):
    """One 16-key tile per query and rank, with no KV before the prompt."""
    n = len(x)
    require(1 <= n <= 16 and x.shape == (n, 2, DIM) and x.dtype == BF, "Invalid narrow KV")
    # The kernel stages K and V separately, replacing even in-bounds future
    # values with zero. Derive the tile membership directly from row lengths.
    padded = F.pad(x.transpose(0, 1), (0, 0, 0, 16 - n))
    prefix = torch.arange(1, n + 1, device=x.device)
    future = torch.arange(16, device=x.device)[None] >= prefix[:, None]
    return padded[None].masked_fill(future[:, None, :, None], 0).flatten(0, 1)


def narrow_dot(q, k):
    """Independent ATen tensor product per row, BF16 operands and FP32 accumulator."""
    n = len(q)
    require(q.shape == (n, HEADS, DIM) and len(k) == n and q.dtype == BF, "Invalid narrow QK")
    lhs = q.view(n * 2, GROUP, DIM)
    rhs = narrow_kv(k).transpose(1, 2)
    dots = torch.bmm(lhs, rhs, out_dtype=torch.float32)
    return dots.to(BF).view(n, HEADS, 16).transpose(0, 1)[..., :n]


def narrow_value(probs, v):
    n = len(v)
    require(probs.shape == (HEADS, n, n) and probs.dtype == BF, "Invalid narrow weights")
    require(not torch.triu(probs.view(torch.int16), diagonal=1).any(), "Nonzero future probability")
    lhs = F.pad(probs.transpose(0, 1), (0, 16 - n)).reshape(n * 2, GROUP, 16)
    part = torch.bmm(lhs, narrow_kv(v), out_dtype=torch.float32)
    # At past=0 and T<=16 there is exactly one PV partial. Preserve the
    # merge's initial positive zero and cast only after the FP32 addition.
    return (0.0 + part).to(BF).view(n, HEADS, DIM)


def replay_context(module, q, k, v, mask, allowed, local):
    """Replace QK, the softmax sum and PV in that order on fixed Q/K/V."""
    from checks.native_text import muse

    require(
        module.scaling == DIM**-0.5 and module.num_key_value_groups == GROUP and not module.training,
        "Unexpected attention configuration",
    )
    heads = [x[None].transpose(1, 2) for x in (q, k, v)]
    output, weights = muse.eager_attention_forward(module, *heads, mask, scaling=module.scaling)
    require(output.dtype == weights.dtype == BF and torch.isfinite(output).all(), "Invalid native output")
    n = len(q)
    narrow = n <= 16
    repeated_k, repeated_v = (x.repeat_interleave(GROUP, dim=1) for x in heads[1:])
    # Keep the complete native shapes for both batched GEMMs. Tile only the
    # alternative GEMMs and the independent row-by-row normalization checks.
    dots = (heads[0] @ repeated_k.transpose(2, 3))[0]
    after_dot = torch.empty_like(weights)
    after_sum = torch.zeros_like(weights)
    candidate = torch.empty_like(output[0])
    stats = Counter()
    example = None
    for a, b, start, stop in tiles(n, local):
        keys = slice(start, stop)
        visible = allowed[a:b]
        reference = dots[:, a:b]
        kwargs = {"mask": mask[0, 0, a:b], "allowed": visible, "scale": module.scaling}
        scaled, terms, total, probs = normalize(reference, **kwargs)
        require(not mismatch(probs, weights[0, :, a:b]).any(), "Native BF16 weights differ")
        # Entries outside the tile stay masked. The probabilities below
        # are checked against full native rows, including all masked keys.
        tile = narrow_dot(q, k) if narrow else rank_dot(q[a:b], k[keys])
        if stop > b:
            compact = rank_dot(q[a:b], k[start:b])
            require(not mismatch(compact, tile[..., :-1]).any(), "SWA alignment changed a BF16 dot")
        changed = mismatch(reference[..., keys], tile) & visible[:, keys]
        dot_count = int(changed.sum())
        stats["qk_bf16"] += dot_count
        if dot_count:
            other = reference.clone()
            other[..., keys] = tile
            new_scaled, terms, total, probs = normalize(other, **kwargs)
            stats["scaled_bf16"] += int((mismatch(scaled, new_scaled) & visible).sum())
        after_dot[0, :, a:b] = probs
        stats["qk_probability_bf16"] += int(mismatch(probs, weights[0, :, a:b]).sum())

        # Use the same FP32 numerator and division. Change *only* the order
        # of positive additions, indexed relative to the tile's first key.
        numerator = terms[..., keys]
        alt_total = denominator(numerator, 256, 8)
        stats["denominator_fp32"] += int(mismatch(total, alt_total).sum())
        new_probs = (numerator / alt_total).to(BF)
        after_sum[0, :, a:b, keys] = new_probs
        different = mismatch(probs, after_sum[0, :, a:b])
        require(not (different & ~visible).any(), "Changed a masked weight")
        count = int(different.sum())
        stats["sum_probability_bf16"] += count
        if count and example is None:
            h, j, key = first(different)
            example = {
                "index": [a + j, h, key],
                "first_visible": max(0, a + j + 1 - WINDOW) if local else 0,
                "numerator": bits(terms[h, j, key]),
                "aten_sum": bits(total[h, j, 0]),
                "tiled_sum": bits(alt_total[h, j, 0]),
                "aten_prob": bits(probs[h, j, key]),
                "tiled_prob": bits(new_probs[h, j, key - start]),
            }
        candidate[a:b] = narrow_value(new_probs, v) if narrow else rank_value(new_probs, v[keys])

    def native_pv(p):
        return (p @ repeated_v)[0].transpose(0, 1).contiguous()

    require(not mismatch(native_pv(weights), output[0]).any(), "Native PV differs")
    stats.setdefault("scaled_bf16", 0)
    stages = output[0], native_pv(after_dot), native_pv(after_sum), candidate
    require(all(torch.isfinite(x).all() for x in stages), "Nonfinite context")
    return stages, dict(stats), example


def compare(stages, recorded):
    native, qk, summed, pv = stages
    changed, residual = mismatch(native, recorded), mismatch(pv, recorded)
    path = mismatch(native, qk).byte() + 2 * mismatch(qk, summed) + 4 * mismatch(summed, pv)
    counts = torch.bincount(path[changed & ~residual].long(), minlength=8).tolist()
    names = ["none", "qk", "sum", "qk+sum", "pv", "qk+pv", "sum+pv", "qk+sum+pv"]
    row = {
        "elements": recorded.numel(),
        "different": int(changed.sum()),
        "unexplained": int(residual.sum()),
        "exact": not bool(residual.any()),
        "attributed": {name: c for name, c in zip(names, counts) if c},
        "cancelled": int(((path != 0) & ~changed & ~residual).sum()),
        "sha256_native_bytes": sha(native.contiguous().cpu().view(torch.uint16).numpy().tobytes()),
        "sha256_tree_bytes": sha(pv.contiguous().cpu().view(torch.uint16).numpy().tobytes()),
    }
    if row["different"]:
        index = first(changed)
        row.update(
            first_index=list(index),
            native_bits=bits(native[index]),
            recorded_bits=bits(recorded[index]),
            path_bits=[bits(stage[index]) for stage in stages],
        )
    if row["unexplained"]:
        index = first(residual)
        row["first_unexplained"] = {
            "index": list(index),
            "candidate": bits(pv[index]),
            "recorded": bits(recorded[index]),
        }
    return row


def bind_replay(replay, key, row):
    previous = replay["observations"][key]
    fields = ["operation", "elements", "different", "sha256_input_file"]
    if row["different"]:
        fields.extend(("first_index", "native_bits", "recorded_bits"))
    if "sha256_native_bytes" in previous:
        fields.append("sha256_native_bytes")
    for name in fields:
        require(previous[name] == row[name], f"Native replay differs at {key}.{name}")
    return "native_digest" if "sha256_native_bytes" in previous else "legacy_summary"


@torch.inference_mode()
def run(args):
    from checks import native_text as native

    folder = args.folder
    manifest_sha = sha((folder / "manifest.json").read_bytes())
    m = read_manifest(folder)
    require(manifest_sha == sha((folder / "manifest.json").read_bytes()), "Manifest changed while reading")
    n = len(m["input_ids"])
    require(1 <= n <= 4096 and n == m["tokens"], "Expected one prefill with 1..4096 tokens")
    require(sha(np.array(m["input_ids"], dtype="<i4").tobytes()) == m["sha256_prompt"], "Wrong prompt hash")
    layers = args.layer or list(range(LAYERS))
    require(len(set(layers)) == len(layers) and all(0 <= i < LAYERS for i in layers), "Invalid layers")
    model, metadata = native.load_model(native.MODEL, args.device)
    text = model.model.language_model
    cfg = text.config
    require(
        (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.sliding_window,
            cfg.num_hidden_layers,
        )
        == (HEADS, 2, DIM, WINDOW, LAYERS),
        "Unexpected model dimensions",
    )
    metadata.update(
        sha256_manifest=manifest_sha,
        sha256_prompt=m["sha256_prompt"],
        tokens=n,
        sp=float(np.float32(m["sp"])),
    )
    replay = None
    if args.replay:
        data = args.replay.read_bytes()
        replay = json.loads(data, object_pairs_hook=unique)
        for key, value in metadata.items():
            require(replay[key] == value, f"Replay metadata differs at {key}")
        metadata["sha256_replay"] = sha(data)
    results, masks, coverage = {}, {}, {}
    for i in layers:
        prefix = f"layer.{i:02d}."
        key = prefix + "context"
        local = i % 4 != 3
        op = "sliding_attention" if local else "full_attention"
        require(cfg.layer_types[i] == op, f"Layer type differs at {i}")
        if op not in masks:
            make = (
                native.muse.create_sliding_window_causal_mask if local else native.muse.create_causal_mask
            )
            mask = make(
                config=cfg,
                inputs_embeds=torch.empty((1, n, cfg.hidden_size), device=args.device, dtype=BF),
                attention_mask=None,
                past_key_values=None,
                position_ids=torch.arange(n, device=args.device)[None],
            )
            visible = checked_mask(mask, n, local)
            masks[op] = mask, visible
            coverage[op] = {
                "visible_pairs": int(visible.sum()),
                "masked_pairs": int((~visible).sum()),
                "rows_excluding_past": max(0, n - WINDOW) if local else 0,
            }

        def read(name, heads, prefix=prefix):
            field = prefix + name
            filename = field + ".bf16"
            shape = [n, heads, DIM]
            require(m["shapes"][filename] == shape and filename not in m["derived"], f"Invalid {filename}")
            raw = (folder / filename).read_bytes()
            digest = sha(raw)
            require(digest == m["sha256_tensors"][filename], f"Corrupt {filename}")
            if replay:
                require(
                    digest == replay["observations"][field]["sha256_input_file"], f"Unpaired {filename}"
                )
            return native.bf16(raw, shape).to(args.device)

        q, k, v = read("q", HEADS), read("k", 2), read("v", 2)
        stages, stats, example = replay_context(text.layers[i].self_attn, q, k, v, *masks[op], local)
        row = compare(stages, read("context", HEADS))
        row.update(
            method="narrow_16_bmm_softmax_256x8_bmm" if n <= 16 else "tiled_qk_softmax_256x8_tiled_pv",
            operation=op,
            changes=stats,
            first_sum_change=example,
            sha256_input_file=m["sha256_tensors"][key + ".bf16"],
        )
        if replay:
            row["replay_binding"] = bind_replay(replay, key, row)
        results[key] = row
    totals = {
        name: sum(row[name] for row in results.values())
        for name in ("different", "unexplained", "elements")
    }
    attributed = Counter()
    for row in results.values():
        attributed.update(row["attributed"])
    return dict(
        **metadata,
        **totals,
        masks=coverage,
        attributed=dict(attributed),
        observations=results,
        layers=len(results),
        native_sum_threads=aten_threads(n),
        native_softmax_fp32_exact=True,
        status="unexplained" if totals["unexplained"] else "reproduced",
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--replay", type=Path)
    parser.add_argument(
        "--layer", action="append", type=int, help="select a layer (repeatable, default all)"
    )
    args = parser.parse_args()
    try:
        require(args.device.type == "cuda", "The native FP32 sum model targets CUDA")
        result = run(args)
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}))
        return 2
    print(json.dumps(result, allow_nan=False, indent=2))
    return int(result["unexplained"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
