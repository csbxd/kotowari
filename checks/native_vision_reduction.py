"""Exact same-operand reduction checks for the vision replay.

These diagnostics never run in the unmodified native capture. Each stage has
one fixed control and must match over the entire BF16 result.
"""

import itertools

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

from .native_vision import ATTENTION_REPLAY


def tree(values):
    while values.shape[-1] > 1:
        lo, hi = values.chunk(2, dim=-1)
        values = lo + hi
    return values


def perception_sum(x):
    """ATen's four FP32 accumulators per lane and descending cross-lane tree."""
    threads = 512 // min(16, 1 << (len(x).bit_length() - 1))
    padded = torch.nn.functional.pad(x, (0, -x.shape[-1] % (4 * threads)))
    groups = padded.view(len(x), -1, threads, 4)
    partial = groups[:, 0]
    for i in range(1, groups.shape[1]):
        partial = partial + groups[:, i]
    a, b, c, d = partial.unbind(-1)
    return tree(a + b + c + d)


def tiled_attention(module, qkv, bounds):
    """Replay the worker's QK tiles, then run one native PV per key domain.

    The worker reuses the full-shape Lt algorithm on query tiles. This control
    actually forms the full BF16 probability matrix, including unaligned
    lengths. A mismatch stays unresolved. Never retry a different PV shape.
    """
    heads = module.num_heads
    q, k, v = [x.reshape(-1, heads, module.head_dim).transpose(0, 1) for x in qkv]
    if (
        not bounds
        or bounds[0] != 0
        or bounds[-1] != q.size(1)
        or any(a >= b for a, b in itertools.pairwise(bounds))
    ):
        raise ValueError("invalid attention boundaries")
    output = torch.empty_like(q)
    for a, b in itertools.pairwise(bounds):
        n = b - a
        key, value = k[:, a:b], v[:, a:b]
        m = n if n <= 3072 else 256
        # At most 8 GiB in an offline replay with an actual local difference.
        full = q.new_empty((heads, n, n))
        scores = q.new_empty((heads, m, n))
        # Anchor the last tile at b. Its recomputed rows replace the overlap.
        for offset in range(0, n, m):
            j = min(offset, n - m)
            rows = slice(a + j, a + j + m)
            torch.bmm(q[:, rows], key.transpose(1, 2), out=scores)
            scaled = scores * module.scaling
            probs = torch.nn.functional.softmax(scaled, dim=-1, dtype=torch.float32)
            full[:, j : j + m] = probs.to(q.dtype)
        output[:, a:b] = torch.bmm(full, value)
    return output.transpose(0, 1).flatten(1)


def witnesses(model, grid, actual, shapes, differences):
    """Try to reproduce all changed bits without using target entries as inputs."""
    tower = model.vision_tower
    device = grid.device

    def read(key, *, index=False):
        name = key + (".i32" if index else ".bf16")
        dtype = torch.int32 if index else torch.bfloat16
        data = torch.from_file(
            str(actual / name), dtype=dtype, size=(actual / name).stat().st_size // dtype.itemsize
        )
        return data.view(shapes[name]).to(device)

    def alternative(stage):
        if stage == "embeddings":
            patch = tower.patch_embedder
            indices, weights = muse.get_vision_interpolation_indices_and_weights(
                grid,
                num_grid_per_side=patch.num_grid_per_side,
                mode=patch.interpolation_mode,
                align_corners=patch.interpolation_align_corners,
                spatial_merge_size=1,
                padding=patch.interpolation_padding,
            )
            terms = patch.position_embedding_table(indices) * weights[:, :, None]
            a, b, c, d = terms.unbind(1)
            return "sequential_position_sum", read("patch_embedding") + (a + b + c + d).bfloat16()
        if stage == "normalized":
            x = read("projection").float()
            mean = perception_sum(x.pow(2)) * (1.0 / x.shape[-1])
            inv = torch.pow(mean + model.perception_emb_norm.eps, -0.5)
            return "perception_rms_packed", (x * inv).bfloat16()
        # Do not classify a different GEMM epilogue as a reduction.
        # In particular, bias rounding in FC2 depends on the native Lt algorithm.
        if stage.startswith("layer.") and stage.endswith(".attention"):
            i = int(stage.split(".")[1])
            qkv = [read(f"layer.{i}.{name}") for name in "qkv"]
            full = tower.config.layer_types[i] == "full_attention"
            bounds = [0, len(qkv[0])] if full else read("windows", index=True).tolist()
            return ATTENTION_REPLAY, tiled_attention(tower.layers[i].attn, qkv, bounds)
        return None

    results = {}
    for name in differences:
        if not name.endswith(".bf16"):
            continue
        stage = name.removesuffix(".bf16")
        candidate = alternative(stage)
        if candidate is None:
            continue
        method, value = candidate
        target = read(stage)
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"invalid reduction result at {stage}")
        different = (value.view(torch.int16) != target.view(torch.int16)).sum().item()
        results[name] = {"method": method, "different": different, "exact": different == 0}
    return results
