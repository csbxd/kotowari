"""Replay every observed BF16 boundary on the recorded operands in Transformers.

python -m checks.native_replay --device cuda:0 validation/merged/code > validation/isolated.json

This is a diagnostic intervention, not an end-to-end model run. Each comparison
is followed by injection of the recorded operand, even on mismatch. A group
that includes a reduction can also contain pointwise operations. Differences
in those groups still need an explanation. Any discrepancy returns status 1.
"""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from checks import native_text as native
from checks.native_text import muse


POINTWISE = {"copy", "sigmoid_gate", "silu_mul", "softcap"}


class Replay:
    def __init__(self, folder):
        self.folder = folder
        data = (folder / "manifest.json").read_bytes()
        self.digest = native.sha256(data)
        self.manifest = json.loads(data, object_pairs_hook=native.unique)
        self.observations = {}

    def check(self, key, actual, operation, *inputs):
        """Compare BF16 *bits* and return the recorded value for the next group."""
        name = key + ".bf16"
        shape = list(actual.shape[1:])
        if (
            actual.dtype != native.BF16
            or actual.shape[0] != 1
            or self.manifest["shapes"].get(name) != shape
        ):
            raise ValueError(f"Unexpected shape or dtype at {name}: {actual.shape}, {actual.dtype}")
        if key in self.observations:
            raise ValueError(f"Repeated observation {name}")
        data = (self.folder / name).read_bytes()
        digest = native.sha256(data)
        if "sha256_tensors" in self.manifest and self.manifest["sha256_tensors"].get(name) != digest:
            raise ValueError(f"Recorded bytes do not match manifest for {name}")
        expected = native.bf16(data, shape)[None].to(actual.device)
        different = actual.view(torch.int16) != expected.view(torch.int16)
        count = int(different.sum())
        row = dict(
            operation=operation,
            includes_reduction=operation not in POINTWISE,
            inputs=inputs,
            derived=name in self.manifest.get("derived", {}),
            sha256_input_file=digest,
            sha256_native_bytes=(
                native.sha256(actual.contiguous().cpu().view(torch.uint16).numpy()) if count else digest
            ),
            elements=actual.numel(),
            different=count,
        )
        if count:
            index = int(different.flatten().int().argmax())
            delta = (actual.float() - expected.float()).abs()
            if not torch.isfinite(delta).all():
                raise FloatingPointError(f"Non-finite replay at {name}")
            coords = list(map(int, np.unravel_index(index, shape)))
            offset = len(self.manifest["input_ids"]) - shape[0] if key in native.FINAL_KEYS else 0
            row.update(
                different_rows=int(different[0].flatten(1).any(1).sum()),
                max_abs=float(delta.max()),
                first_index=coords,
                first_position=coords[0] + offset,
                native_value=float(actual.flatten()[index]),
                recorded_value=float(expected.flatten()[index]),
                native_bits=f"{int(actual.view(torch.int16).flatten()[index]) & 65535:04x}",
                recorded_bits=f"{int(expected.view(torch.int16).flatten()[index]) & 65535:04x}",
            )
        self.observations[key] = row
        return expected

    def attach_layer(self, layer, i, directions, scale):
        p = f"layer.{i:02d}."
        previous = f"layer.{i - 1:02d}.out" if i else "embed"

        def observe(module, name, op, *deps, heads=False):
            def replace(_module, _inputs, output):
                x = output.unflatten(-1, (-1, layer.self_attn.head_dim)) if heads else output
                return self.check(p + name, x, op, *deps).reshape_as(output)

            module.register_forward_hook(replace)

        def before(module, name, op, *deps):
            def replace(_module, inputs):
                x = self.check(p + name, inputs[0], op, *deps)
                if name == "attn":
                    # The decoder has *already* saved an alias for its FFN skip
                    # branch. Replace both its residual and pre-MLP norm input.
                    inputs[0].copy_(x)
                else:
                    return (x,)

            module.register_forward_pre_hook(replace)

        def finish(_module, _inputs, output):
            x = self.check(p + "ffn", output, "post_norm_add", p + "attn", p + "down_raw")
            if i and scale:
                y = native.project(x, i, directions, scale)
                return self.check(p + "out", y, "sp", p + "ffn", f"directions[{i - 1}]")
            return self.check(p + "out", x, "copy", p + "ffn")

        observe(layer.input_layernorm, "pre", "centered_rms", previous)
        for name in ("q", "k", "v", "gate"):
            observe(
                getattr(layer.self_attn, name + "_proj"), name + "_raw", "linear", p + "pre", heads=True
            )
        before(layer.self_attn.o_proj, "gated", "sigmoid_gate", p + "context", p + "gate_raw")
        observe(layer.self_attn.o_proj, "o_raw", "linear", p + "gated")
        before(layer.pre_feedforward_layernorm, "attn", "post_norm_add", previous, p + "o_raw")
        observe(layer.pre_feedforward_layernorm, "mlp_pre", "centered_rms", p + "attn")
        observe(layer.mlp.gate_proj, "gate", "linear", p + "mlp_pre")
        observe(layer.mlp.up_proj, "up", "linear", p + "mlp_pre")
        before(layer.mlp.down_proj, "down_in", "silu_mul", p + "gate", p + "up")
        observe(layer.mlp.down_proj, "down_raw", "linear", p + "down_in")
        layer.register_forward_hook(finish)

    def attention(self):
        eager = muse.eager_attention_forward

        def substitute(module, query, key, value, *args, **kwargs):
            i = module.layer_idx
            p = f"layer.{i:02d}."
            rope = "_rope" if module.config.layer_rope_theta[i] else ""

            def heads(x, name, op):
                target = self.check(p + name, x.transpose(1, 2), op, p + name + "_raw")
                return target.transpose(1, 2)

            q = heads(query, "q", "q_norm_scale" + rope)
            k = heads(key, "k", "k_norm" + rope)
            v = heads(value, "v", "copy")
            context, weights = eager(module, q, k, v, *args, **kwargs)
            op = module.config.layer_types[i]
            return self.check(p + "context", context, op, p + "q", p + "k", p + "v"), weights

        return patch.object(muse, "eager_attention_forward", substitute)

    def report(self, metadata, layers):
        entries = self.observations
        if len(entries) != layers * native.LAYER_OBSERVATIONS + 4:
            raise RuntimeError("Incomplete replay")
        mismatches = [k for k, v in entries.items() if v["different"]]
        groups = {}
        for row in entries.values():
            key = row["operation"]
            group = groups.setdefault(key, dict(tensors=0, changed_tensors=0, elements=0, different=0))
            group["tensors"] += 1
            group["changed_tensors"] += int(bool(row["different"]))
            group["max_abs"] = max(group.get("max_abs", 0.0), row.get("max_abs", 0.0))
            for field in ("elements", "different"):
                group[field] += row[field]
        return dict(
            **metadata,
            sha256_manifest=self.digest,
            status="differences" if mismatches else "exact",
            tensors=len(entries),
            changed_tensors=len(mismatches),
            elements=sum(row["elements"] for row in entries.values()),
            different=sum(row["different"] for row in entries.values()),
            first_difference=next(iter(mismatches), None),
            pointwise_mismatches=[k for k in mismatches if not entries[k]["includes_reduction"]],
            groups=groups,
            observations=entries,
        )


@torch.inference_mode()
def run(args, root=native.MODEL):
    replay = Replay(args.folder)
    m = replay.manifest
    if m.get("replay_sha256") is not None or m.get("layer") is not None:
        raise ValueError("Use a complete native or merged CUDA trace, not a layer replay")
    model, metadata = native.load_model(root, args.device)
    text = model.model.language_model
    cfg = text.config
    ids, scale = m["input_ids"], float(np.float32(m["sp"]))
    n = len(ids)
    rows = m["logits_rows"]
    if not 1 <= rows <= n <= cfg.max_position_embeddings or not 0 <= scale <= 2:
        raise ValueError("Invalid trace lengths or projection scale")
    if not all(type(i) is int and 0 <= i < cfg.vocab_size for i in ids):
        raise ValueError("Invalid input IDs")
    digest = native.sha256(np.array(ids, dtype="<i4").tobytes())
    if digest != m["sha256_prompt"]:
        raise ValueError("Prompt digest mismatch")
    metadata.update(
        sha256_prompt=digest,
        tokens=n,
        logits_rows=rows,
        sp=scale,
        source_packed_lengths=m.get("packed_lengths", [n]),
        verified_tensor_digests="sha256_tensors" in m,
    )
    directions = None
    if scale:
        directions, sha = native.load_directions(args.direction, cfg, args.device)
        if sha != m["sha256_directions"]:
            raise ValueError("SP direction mismatch")
        metadata["sha256_directions"] = sha

    media = {}
    for kind, features in native.recorded_media(args.folder, m, model.config, args).items():
        media[kind] = muse.BaseModelOutputWithPooling(pooler_output=(features,))
        metadata["sha256_" + kind] = m["sha256_" + kind]

    def start(_module, inputs):
        recorded = replay.check("embed", inputs[0], "embedding_rms_merge", "input_ids", *media)
        if media:
            for x in (inputs[0], recorded):
                bits = x[0].cpu().view(torch.uint16).numpy()
                native.check_media_rows(ids, bits, m, native.media_tokens(model.config))
        return (recorded,)

    def final(_module, inputs):
        return (replay.check("final", inputs[0], "rms", f"layer.{len(text.layers) - 1:02d}.out"),)

    text.layers[0].register_forward_pre_hook(start)
    for i, layer in enumerate(text.layers):
        replay.attach_layer(layer, i, directions, scale)
    model.lm_head.register_forward_pre_hook(final)
    model.lm_head.register_forward_hook(lambda _m, _a, y: replay.check("raw_logits", y, "linear", "final"))
    with replay.attention():
        result = model(
            input_ids=torch.tensor([ids], device=args.device),
            mm_encoder_outputs=media,
            logits_to_keep=rows,
            use_cache=False,
            return_dict=True,
        )
    replay.check("logits", result.logits, "softcap", "raw_logits")
    return replay.report(metadata, len(text.layers))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="one merged CUDA case or a native trace for self-check")
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument("--direction", type=Path, default=Path("direction.bin"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    try:
        report = run(args)
    except (ValueError, KeyError, OSError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(report["changed_tensors"] != 0)


if __name__ == "__main__":
    sys.exit(main())
