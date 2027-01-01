"""Bitwise long-context Coder393 attention witness. Run from the repo root.

python -m checks.long_attention --compile-only build/check_long_attention.so
python -m checks.long_attention CAPTURE/69632 --device cuda:0
python -m checks.long_attention CAPTURE/1048536 --t 8
python -m checks.long_attention MERGED/code --repeat-to 1048576 --t 128

Use --inventory to inspect and hash inputs on CPU. --expect FILE binds the run
to a previously emitted inventory. The reference uses all keys and all 32 heads
at each selected query. A different query count can change GEMM reductions.
"""

import argparse
import ctypes as ct
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from checks.compare_traces import LAYERS, VOCAB, read_manifest, require, sha, unique
from checks.reduce_attention import (
    BF,
    DIM,
    GROUP,
    HEADS,
    bits,
    compare,
    denominator,
    first,
    mismatch,
    tree,
)

# Coder393 BF16 SHA256SUMS at 3e1508a670e83a619ee9b7d932455bfc4b752ede.
CONFIG_SHA = "7e438b19163a4b1a620e2f54e87512bb799abd24f662555d1047ce395746cf3e"
INDEX_SHA = "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780"
MASKING_SHA = "af3d84dfe82a0b57c40625c89fb32b2cd6bf7351432ee5e76a9e8eac4289575b"
CAP, STRIPE = 1 << 20, 4096
FP = torch.float32
BRIDGE = Path(__file__).with_name("check_long_attention.cu")
HEADERS = [Path(f"cuda/native_{name}.cuh") for name in ("attention", "long", "prefill")]


def ceildiv(x, n):
    return (x + n - 1) // n


def pad16(n):
    return ceildiv(n, 16) * 16


def plan(n, t):
    """Mode, maximum tile width, PV split. Only the two long paths are eligible."""
    past = n - t
    require(1 <= t <= 4096 and n <= CAP and past >= 8192, "Invalid n or t")
    if t >= 256 or (t >= 64 and past >= 65536):
        return "prefill", 512 if n <= 262144 else 128, STRIPE
    require(past >= 65536, "This shape does not launch either long path")
    tile = min(256, (128 << 20) // (GROUP * pad16(n)))
    return ("long_narrow", tile, 2048) if t <= 16 else ("long_wide", tile, STRIPE)


def select(t, tile, rows):
    if rows is None:
        if t <= 8:
            return list(range(t))
        mids = [p + d for p in (tile, t // 2, (t - 1) // tile * tile) for d in (-1, 0)]
        return sorted({0, t - 1} | {j for j in mids if 0 <= j < t})
    require(
        len(set(rows)) == len(rows) and rows and all(0 <= j < t for j in rows),
        "Bad row indices",
    )
    return sorted(rows)


def digest(x):
    return sha(x.contiguous().cpu().view(torch.uint8).numpy())


def check_equal(a, b, name):
    diff = mismatch(a, b)
    if diff.any():
        idx = first(diff)
        raise ValueError(
            f"{name}: {int(diff.sum())} different, first {idx}: {bits(a[idx])} vs {bits(b[idx])}"
        )


def read_inputs(folder, layer, repeat_to=None, t=None):
    """Return a stable inventory, then rank-local BF16 tensors on the host."""
    require(
        sys.byteorder == "little" and 0 <= layer < LAYERS and layer % 4 == 3,
        "Expected full layer",
    )
    stem = f"layer.{layer:02d}."
    files = {}

    def load(name, shape, shapes, manifest=None):
        file = folder / name
        require(shapes[name] == list(shape), f"Unexpected shape for {name}")
        require(file.stat().st_size == 2 * math.prod(shape), f"Wrong byte count for {name}")
        raw = np.memmap(file, dtype="<u2", mode="c", shape=shape)
        for a in range(0, shape[0], 2048):
            require(not np.any((raw[a : a + 2048] & 0x7F80) == 0x7F80), f"Nonfinite {name}")
        files[name] = sha(raw)
        if manifest is not None:
            require(name not in manifest["derived"], f"Derived {name}")
            require(files[name] == manifest["sha256_tensors"][name], f"Corrupt {name}")
        return torch.from_numpy(raw).view(BF)

    ranks = []
    if repeat_to is not None:
        require(t is not None, "Supply --t for a cyclic expansion")
        n = repeat_to
        plan(n, t)
        raw = (folder / "manifest.json").read_bytes()
        m = read_manifest(folder)
        require(raw == (folder / "manifest.json").read_bytes(), "Manifest changed")
        files["manifest.json"] = sha(raw)
        count = m["tokens"]
        require(
            count == len(m["input_ids"]) and count < n,
            "Expected a shorter merged prompt",
        )
        prompt = np.asarray(m["input_ids"], dtype="<i4")
        require(sha(prompt) == m["sha256_prompt"], "Merged prompt hash mismatch")
        rows = torch.arange(n) % count
        for name, heads in (("q", HEADS), ("k", 2), ("v", 2)):
            x = load(stem + name + ".bf16", (count, heads, DIM), m["shapes"], m)
            if name == "q":
                q = x.index_select(0, rows[-t:])
                ranks = [{"q": a.contiguous()} for a in q.chunk(2, dim=1)]
            else:
                for r, rank in enumerate(ranks):
                    rank[name] = x[:, r].index_select(0, rows)
        info = {
            "source": "cyclic_merged_qkv",
            "synthetic": True,
            "source_tokens": count,
            "sp": m["sp"],
        }
    else:
        raw = (folder / "prompt.bin").read_bytes()
        prompt = np.frombuffer(raw, dtype="<i4")
        n = len(prompt)
        require(
            0 < n <= CAP and prompt.min() >= 0 and prompt.max() < VOCAB,
            "Invalid prompt.bin",
        )
        files["prompt.bin"] = sha(raw)
        observed = None
        for r in range(2):
            prefix = f"rank{r}/"
            key = prefix + stem
            raw = (folder / prefix / "shapes.json").read_bytes()
            files[prefix + "shapes.json"] = sha(raw)
            shapes = json.loads(raw, object_pairs_hook=unique)
            length = shapes[key + "q.bf16"][0]
            require(type(length) is int and 1 <= length <= n, "Bad captured query count")
            if observed is None:
                observed = length
                if t is None:
                    t = length
                require(t <= observed, "Missing captured queries")
                plan(n, t)
            require(length == observed, "Rank query counts differ")
            rank = {}
            for name in ("q", "k", "v", "context"):
                kv = name in ("k", "v")
                shape = (n, 1, DIM) if kv else (length, GROUP, DIM)
                x = load(key + name + ".bf16", shape, shapes)
                if kv:
                    rank[name] = x[:, 0]
                elif name == "q" or t == observed:
                    rank[name] = x[-t:]
            ranks.append(rank)
        info = {
            "source": "captured_qkv",
            "synthetic": False,
            "captured_t": observed,
            "regrouped": t != observed,
        }

    info.update(
        n=n,
        past=n - t,
        t=t,
        layer=layer,
        sha256_prompt=sha(prompt),
        sha256_files=files,
        sha256_operands=[{name: digest(rank[name]) for name in "qkv"} for rank in ranks],
        compare_captured_context="context" in ranks[0],
        prompt_source="short_merged_trace" if repeat_to is not None else "KOTOWARI_FULL_SCORES_fixture",
    )
    return info, ranks


def source_id():
    return sha(b"".join(bytes.fromhex(sha(p.read_bytes())) for p in [BRIDGE, *HEADERS]))


def build(path):
    subprocess.run(
        [
            os.environ.get("NVCC", "nvcc"),
            "-O3",
            "-std=c++17",
            "-arch=sm_89",
            "-allow-unsupported-compiler",
            "--expt-relaxed-constexpr",
            "-Xcompiler=-pthread,-fPIC",
            "-Icuda",
            "-shared",
            f"-DLONG_SOURCE={source_id()}",
            str(BRIDGE),
            "-lcublas",
            "-o",
            str(path),
        ],
        check=True,
    )


class Bridge:
    def __init__(self, path, device):
        self.lib = ct.CDLL(str(path.resolve()))
        self.lib.long_source.restype = ct.c_char_p
        require(
            self.lib.long_source().decode() == source_id(),
            "Recompile the long attention bridge",
        )
        self.stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        self.scratch = torch.empty(320 << 20, device=device, dtype=torch.uint8)

    def launch(self, fn, arrays, *params):
        require(
            all(
                x.device == self.scratch.device and x.is_contiguous() and x.data_ptr() % 32 == 0
                for x in arrays
            ),
            "Misplaced, misaligned or strided operand",
        )
        rc = fn(*(ct.c_void_p(x.data_ptr()) for x in arrays), *params, self.stream)
        require(rc == 0, f"{fn.__name__} returned {rc}")

    def forward(self, q, k, v, past, mode=None):
        require(
            q.shape == (len(q), GROUP, DIM) and k.shape == v.shape == (len(k), DIM),
            "Invalid QKV",
        )
        require(
            q.dtype == k.dtype == v.dtype == BF and past + len(q) <= len(k),
            "Invalid forward range",
        )
        path = {None: 0, "prefill": 1, "long_narrow": 2, "long_wide": 3}[mode]
        out = torch.full_like(q, torch.nan)
        self.launch(self.lib.long_forward, [q, k, v, out, self.scratch], len(q), past, path)
        require(torch.isfinite(out).all(), "Nonfinite production context")
        return out

    def product(self, lhs, rhs, end, split=0, parts=1):
        ld = len(rhs)
        require(
            rhs.shape == (ld, DIM) and lhs.shape == (GROUP, ld if split else DIM),
            "Invalid WMMA shape",
        )
        require(lhs.dtype == rhs.dtype == BF, "Expected BF16 WMMA operands")
        shape = (parts, GROUP, DIM) if split else (GROUP, ld)
        out = torch.empty(shape, device=lhs.device, dtype=FP)
        self.launch(self.lib.long_product, [lhs, rhs, out], ld, end, split, parts)
        return out


def aten_sum(x):
    """PyTorch 2.16.0 CUDA FP32 contiguous last axis, 1024-thread block.

    The global path aligns each row independently. A partial head and tail
    are scalar-strided, even if the tail happens to contain whole float4s.
    """
    n = x.shape[-1]
    require(
        n > 8192 and x.dtype == FP and x.is_contiguous(),
        "Expected long contiguous FP32 rows",
    )
    if ceildiv(n, 1024) < 10:
        return denominator(x, 1024, 1)
    if n % 4 == 0 and n < (49152 - 128) // 4:
        return denominator(x, 1024, 4)
    rows = x.view(-1, n)
    out = x.new_empty((len(rows), 1))
    period = 4 // math.gcd(4, n)
    for start in range(min(period, len(rows))):
        shift = start * n % 4
        a = rows[start::period]
        sums = x.new_zeros((len(a), 1024))
        if shift:
            sums[:, shift:] += a[:, : 1024 - shift]
            a = a[:, 1024 - shift :]
        cut = a.shape[1] // 4096 * 4096
        for group in a[:, :cut].split(4096, -1):
            if group.numel():
                for i in range(4):
                    sums += group[:, i::4]
        for tail in a[:, cut:].split(1024, -1):
            sums[:, : tail.shape[1]] += tail
        out[start::period] = tree(tree(sums.view(-1, 32, 32)).squeeze(-1))
    return out.view(*x.shape[:-1], 1)


def alternate_sum(x, prefill):
    """Change only the reductions within and across 4096-key stripes."""
    require(x.dtype == FP and 0 < x.shape[-1] <= CAP, "Expected finite-length FP32 rows")
    padded = F.pad(x, (0, -x.shape[-1] % STRIPE))
    bands = padded.unflatten(-1, (-1, STRIPE))
    if prefill:
        # Keys 8i+2l, 8i+2l+1 go to lane l. Add the pair BEFORE its lane sum.
        pairs = bands[..., 0::2] + bands[..., 1::2]
        lanes = pairs.new_zeros((*pairs.shape[:-1], 4))
        for group in pairs.unflatten(-1, (-1, 4)).unbind(-2):
            lanes += group
        parts = tree(lanes)
    else:
        parts = denominator(bands, 256, 8)
    return denominator(parts.squeeze(-1), 256, 1)


def normalize(dot, mask, visible, scale):
    require(dot.dtype == BF and torch.isfinite(dot).all(), "Nonfinite BF16 QK")
    scaled = dot * scale
    check_equal(scaled, (dot.float() * scale).to(BF), "Scale")
    scores = scaled + mask
    logits = scaled.masked_fill(~visible, -torch.inf)
    peak = logits.float().amax(-1, keepdim=True)
    terms = torch.exp(logits.float() - peak)
    f = scores.float()
    check_equal(terms, torch.exp(f - f.amax(-1, keepdim=True)), "Mask numerators")
    total = aten_sum(terms)
    probs = terms / total
    require(torch.isfinite(probs).all(), "Nonfinite probabilities")
    check_equal(probs, F.softmax(scores, dim=-1, dtype=FP), "ATen FP32 probabilities")
    return logits, peak, terms, total, probs.to(BF)


def merge_parts(parts, count):
    require(parts.dtype == FP and 0 < count <= len(parts), "Invalid PV partials")
    merged = torch.zeros_like(parts[0])
    for p in parts[:count].unbind(0):
        merged += p
    return merged.to(BF)


def observe(bridge, q, k, v, n, rows, context):
    """Snapshot only selected scratch rows. Production runs the complete t first."""
    t, past = len(q), n - len(q)
    mode, tile, split = plan(n, t)
    out = bridge.forward(q, k, v, past)
    if context is not None:
        check_equal(context.to(out.device), out, "Captured vs production context")
    saved = {}
    for base in sorted({j // tile * tile for j in rows}):
        stop = min(t, base + tile)
        coverage = past + stop
        if base or stop != t:
            direct = bridge.forward(q[base:stop], k, v, past + base, mode)
            check_equal(out[base:stop], direct, f"Production vs direct tile {base}")
        # Long mode starts after the 128M BF16 score slots. Prefill starts
        # at byte zero. Both lay out FP32 [part,query,head,dim] then float2.
        first_byte = 0 if mode == "prefill" else 256 << 20
        scratch = bridge.scratch[first_byte:].view(FP)
        span = stop - base
        parts = ceildiv(coverage, split)
        size = parts * span * GROUP * DIM
        pv = scratch[:size].view(parts, span, GROUP, DIM)
        stats = scratch[size : size + span * GROUP * 2].view(span, GROUP, 2)
        for j in rows:
            if base <= j < stop:
                i = j - base
                logits = None
                if mode != "prefill":
                    length = span * GROUP * pad16(coverage)
                    logits = bridge.scratch.view(BF)[:length].view(span, GROUP, -1)[i].clone()
                saved[j] = (stats[i].clone(), pv[:, i].clone(), logits)
    return out, saved


def row_witness(bridge, module, q, k, v, n, pos, mode, split, recorded, scratch):
    """Each group uses every key. Inputs remain rank-major until the official call."""
    from transformers.masking_utils import eager_mask

    from checks.native_text import muse

    h = len(q) * GROUP
    end = pos + 1
    require(0 < end <= n and len(k) == len(v) == len(q) == len(scratch), "Bad row operands")
    visible = torch.arange(n, device=q.device) < end
    official = eager_mask(batch_size=1, q_length=1, kv_length=n, q_offset=pos, dtype=BF, device=q.device)
    require(official.shape == (1, 1, 1, n) and official.dtype == BF, "Unexpected eager mask")
    mask = official[0, 0, 0]
    check_equal(mask, q.new_zeros(n).masked_fill_(~visible, torch.finfo(BF).min), "Causal mask")
    q0 = q.reshape(1, h, 1, DIM)
    k0, v0 = k[None, :, :n], v[None, :, :n]
    output, weights = muse.eager_attention_forward(module, q0, k0, v0, official, scaling=module.scaling)
    require(
        output.shape == (1, 1, h, DIM) and weights.shape == (1, h, 1, n),
        "Bad eager shape",
    )
    require(
        output.dtype == weights.dtype == BF and torch.isfinite(output).all(),
        "Invalid eager output",
    )
    dots = (q0 @ muse.repeat_kv(k0, GROUP).transpose(2, 3)).view(h, n)
    ref_logits, peak, terms, total, probs = normalize(dots, mask, visible, module.scaling)
    check_equal(probs, weights.view(h, n), "Eager BF16 weights")
    require(not probs[:, end:].view(torch.int16).any(), "Nonzero masked probability")
    values = muse.repeat_kv(v0, GROUP)

    def pv(p):
        return (p.view(1, h, 1, n) @ values)[0].transpose(0, 1).contiguous()

    check_equal(pv(probs), output[0], "Eager context")
    # A single, predetermined 16x16x16 WMMA sequence per output fragment.
    alt = torch.cat([bridge.product(a, b, end).to(BF)[:, :n] for a, b in zip(q, k)])
    changed = mismatch(dots, alt) & visible
    changes = {"qk_bf16": int(changed.sum())}
    logits = ref_logits
    if changes["qk_bf16"]:
        logits, peak, terms, total, probs = normalize(alt, mask, visible, module.scaling)
    changes["scaled_bf16"] = int(mismatch(ref_logits, logits).sum())
    changes["qk_probability_bf16"] = int(mismatch(probs, weights.view(h, n)).sum())
    after_dot = pv(probs)

    alt_total = alternate_sum(terms, mode == "prefill")
    new_probs = (terms / alt_total).to(BF)
    require(not new_probs[:, end:].view(torch.int16).any(), "Changed masked probability")
    changes["denominator_fp32"] = int(mismatch(total, alt_total).sum())
    different = mismatch(new_probs, probs)
    changes["sum_probability_bf16"] = int(different.sum())
    example = None
    if changes["sum_probability_bf16"]:
        head, key = first(different)
        example = {
            "head": head,
            "key": key,
            "numerator": bits(terms[head, key]),
            "aten_sum": bits(total[head, 0]),
            "tiled_sum": bits(alt_total[head, 0]),
            "aten_prob": bits(probs[head, key]),
            "tiled_prob": bits(new_probs[head, key]),
        }
    after_sum = pv(new_probs)
    # No values from the recorded output or scratch participate in the
    # arithmetic. Compare every FP32 statistic and PV partial before rounding.
    predictions = []
    for r, (stats, partials, stored) in enumerate(scratch):
        group = slice(r * GROUP, (r + 1) * GROUP)
        if stored is not None:
            width = stored.shape[-1]
            padded = F.pad(logits[group], (0, pad16(n) - n), value=-torch.inf)
            check_equal(padded[:, :width], stored, "Scaled logits")
        check_equal(peak[group, 0], stats[:, 0], "Global maximum")
        check_equal(alt_total[group, 0], stats[:, 1], "Alternate denominator")
        lhs = F.pad(new_probs[group], (0, pad16(n) - n))
        part = bridge.product(lhs, v[r], end, split, len(partials))
        require(torch.isfinite(part).all(), "Nonfinite PV partial")
        check_equal(part, partials, "PV partials")
        count = ceildiv(end, split) if mode == "long_narrow" else len(part)
        predictions.append(merge_parts(part, count))
    candidate = torch.cat(predictions)[None]
    stages = output[0], after_dot, after_sum, candidate
    require(all(torch.isfinite(x).all() for x in stages), "Nonfinite context")
    result = compare(stages, recorded)
    result.update(
        position=pos,
        visible_pairs=end * h,
        masked_pairs=(n - end) * h,
        aten_probabilities_fp32=h * n,
        scratch_statistics_fp32=h * 2,
        scratch_logits_bf16=sum(0 if s is None else s.numel() for _, _, s in scratch),
        scratch_pv_fp32=sum(p.numel() for _, p, _ in scratch),
        changes=changes,
        first_sum_change=example,
        sha256_production_bytes=digest(recorded),
    )
    return result


@torch.inference_mode()
def run(args, info, ranks):
    from transformers import masking_utils

    from checks import native_text as native

    device = args.device
    require(
        device.type == "cuda" and torch.__version__.split("+")[0] == "2.16.0",
        "Requires CUDA PyTorch 2.16.0",
    )
    require(torch.cuda.get_device_capability(device) == (8, 9), "Expected sm_89")
    torch.cuda.reset_peak_memory_stats(device)
    model, metadata = native.load_model(native.MODEL, device)
    require(
        metadata["sha256_config"] == CONFIG_SHA and metadata["sha256_index"] == INDEX_SHA,
        "Expected the Coder393 BF16 configuration and weight index",
    )
    require(sha(Path(masking_utils.__file__).read_bytes()) == MASKING_SHA, "Unexpected masking_utils")
    text = model.model.language_model
    cfg = text.config
    module = text.layers[info["layer"]].self_attn
    require(
        (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.num_hidden_layers,
        )
        == (HEADS, 2, DIM, CAP, LAYERS)
        and cfg.layer_types[info["layer"]] == "full_attention"
        and module.scaling == DIM**-0.5
        and module.num_key_value_groups == GROUP
        and not module.training,
        "Unexpected Coder393 attention configuration",
    )
    bridge = Bridge(args.lib, device)
    n, t = info["n"], info["t"]
    mode, tile, split = plan(n, t)
    rows = select(t, tile, args.row)
    metadata.update(
        sha256_bridge=sha(args.lib.read_bytes()),
        sha256_source=source_id(),
        sha256_witness=sha(Path(__file__).read_bytes()),
        sha256_masking=MASKING_SHA,
        torch_git=torch.version.git_version,
        cuda=torch.version.cuda,
        inventory=info,
        path=mode,
        tile=tile,
        split=split,
        query_rows=rows,
        eager_heads=GROUP if args.rankwise else HEADS,
        eager_queries_per_call=1,
        mask="transformers_eager_mask_bf16",
        full_model=False,
    )

    def stack(name):
        z = torch.empty(
            (2, t, GROUP, DIM) if name == "q" else (2, pad16(n), DIM),
            device=device,
            dtype=BF,
        )
        for dst, rank in zip(z, ranks):
            dst[: len(rank[name])].copy_(rank[name])
            dst[len(rank[name]) :].zero_()
        return z

    q, k, v = map(stack, "qkv")
    captures = [
        observe(bridge, q[r], k[r], v[r], n, rows, rank.get("context")) for r, rank in enumerate(ranks)
    ]
    for r in range(2):
        for name, operand in zip("qkv", (q[r], k[r, :n], v[r, :n])):
            require(
                digest(operand) == info["sha256_operands"][r][name],
                f"Rank {r} {name} changed before eager evaluation",
            )
    obs, causes = [], Counter()
    for j in rows:
        for a, b in [(0, 1), (1, 2)] if args.rankwise else [(0, 2)]:
            group = captures[a:b]
            recorded = torch.cat([out[j] for out, _ in group])[None]
            row = row_witness(
                bridge,
                module,
                q[a:b, j],
                k[a:b],
                v[a:b],
                n,
                n - t + j,
                mode,
                split,
                recorded,
                [saved[j] for _, saved in group],
            )
            row.update(query_row=j, first_head=a * GROUP)
            obs.append(row)
            causes.update(row["attributed"])
    counts = {
        key: sum(r[key] for r in obs)
        for key in (
            "elements",
            "different",
            "unexplained",
            "cancelled",
            "visible_pairs",
            "masked_pairs",
            "aten_probabilities_fp32",
            "scratch_statistics_fp32",
            "scratch_logits_bf16",
            "scratch_pv_fp32",
        )
    }
    require(counts["elements"] == len(rows) * HEADS * DIM, "Incomplete row coverage")
    require(
        counts["visible_pairs"] == HEADS * sum(n - t + j + 1 for j in rows),
        "Incomplete key coverage",
    )
    torch.cuda.synchronize(device)
    return dict(
        **metadata,
        **counts,
        attributed=dict(causes),
        observations=obs,
        captured_context_elements=t * HEADS * DIM if info["compare_captured_context"] else 0,
        sha256_production_context=[digest(out) for out, _ in captures],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        status="unexplained" if counts["unexplained"] else "reproduced",
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--compile-only", type=Path)
    parser.add_argument("--lib", type=Path, default=Path("build/check_long_attention.so"))
    parser.add_argument("--t", type=int, help="use only this many final queries")
    parser.add_argument("--row", action="append", type=int, help="zero-based query within t, repeatable")
    parser.add_argument("--repeat-to", type=int, help="cyclic expansion of a merged short trace")
    parser.add_argument(
        "--rankwise",
        action="store_true",
        help="run eager on each 16-head group separately",
    )
    parser.add_argument("--inventory", action="store_true", help="CPU input validation only")
    parser.add_argument("--expect", type=Path, help="require matching input inventory")
    args = parser.parse_args()
    if args.compile_only:
        args.compile_only.parent.mkdir(parents=True, exist_ok=True)
        build(args.compile_only)
        return 0
    if not args.folder:
        parser.error("supply a trace directory")
    try:
        info, ranks = read_inputs(args.folder, args.layer, args.repeat_to, args.t)
        if args.expect:
            expected = json.loads(args.expect.read_bytes(), object_pairs_hook=unique)
            require(info == expected, "Inventory mismatch")
        if args.inventory:
            print(json.dumps(info, indent=2, allow_nan=False))
            return 0
        with torch.cuda.device(args.device):
            result = run(args, info, ranks)
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        OSError,
        RuntimeError,
        AttributeError,
    ) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}))
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["unexplained"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
