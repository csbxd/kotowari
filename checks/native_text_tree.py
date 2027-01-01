"""Isolate the effect of the reduction schedule in cuda/ops.cuh.

python -m checks.native_text_tree validation/merged/code --device cuda:0 --replay validation/isolated.json

Evaluate each group twice on identical captured inputs. Change only the FP32
mean inside the official norms, or the FP32 dot in SP. All downstream operations
including casts, RoPE and residual addition are the same in both calls.
"""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open

from checks import native_text as native


def warp(x):
    # Lane zero of warpsum: XOR at distances 16, 8, 4, 2 and 1.
    for width in (16, 8, 4, 2, 1):
        x = x[..., :width] + x[..., width:]
    return x.squeeze(-1)


def block(lanes):
    partial = warp(lanes.unflatten(-1, (-1, 32)))
    return warp(torch.nn.functional.pad(partial, (0, 32 - partial.shape[-1])))


def tree_mean(squares, dim, keepdim):
    if squares.dtype != torch.float32 or dim != -1 or not keepdim:
        raise ValueError("Expected last-axis FP32 mean of squares")
    n = squares.shape[-1]
    if n not in (128, 6656):
        raise ValueError(f"Unsupported RMS width {n}")
    # preparekv: 64 threads add a pair. row_inv: 512 threads each add
    # 13 elements in ascending order. The first square is nonnegative.
    width = 64 if n == 128 else 512
    lanes = squares[..., :width]
    for offset in range(width, n, width):
        lanes = lanes + squares[..., offset : offset + width]
    return (block(lanes) * (1.0 / n)).unsqueeze(-1)


def check_fma(device):
    # An unfused multiply followed by add gives zero instead of 2^-30.
    a = torch.full((2, 512), 1 + 2**-7, device=device)
    b = torch.full((512,), 1 + 2**-23, device=device)
    if not (torch.addcmul(-(a * b), a, b) == 2**-30).all():
        raise RuntimeError("addcmul did not use the fused FP32 multiply-add required by project")


def tree_dot(h, v):
    if h.dtype != torch.float32 or v.dtype != torch.float32 or h.shape[-1] != 6656:
        raise ValueError("Expected the FP32 SP inputs")
    lanes = torch.zeros_like(h[..., :512])
    for offset in range(0, 6656, 512):
        lanes = torch.addcmul(lanes, h[..., offset : offset + 512], v[offset : offset + 512])
    return block(lanes)


def digest(x):
    return native.sha256(x.contiguous().cpu().view(torch.uint16).numpy())


class Witness:
    def __init__(self, args, metadata):
        self.device = args.device
        self.folder = args.folder
        data = (self.folder / "manifest.json").read_bytes()
        self.m = json.loads(data, object_pairs_hook=native.unique)
        self.metadata = dict(metadata, sha256_manifest=native.sha256(data))
        self.reference = None
        if args.replay:
            data = args.replay.read_bytes()
            self.reference = json.loads(data, object_pairs_hook=native.unique)
            for k in (
                "sha256_manifest",
                "sha256_modeling",
                "sha256_config",
                "sha256_index",
                "device",
                "torch",
            ):
                if self.reference[k] != self.metadata[k]:
                    raise ValueError(f"Different {k} in same-operand replay")
            self.metadata["sha256_replay"] = native.sha256(data)
        self.observations = {}

    def read(self, key):
        name = key + ".bf16"
        data = (self.folder / name).read_bytes()
        sha = native.sha256(data)
        if self.m["sha256_tensors"][name] != sha:
            raise ValueError(f"Digest mismatch in {name}")
        if self.reference:
            if self.reference["observations"][key]["sha256_input_file"] != sha:
                raise ValueError(f"Replayed different bytes for {name}")
        return native.bf16(data, self.m["shapes"][name])[None].to(self.device)

    def compare(self, key, kind, usual, alternate):
        recorded = self.read(key)
        if not (
            usual.dtype == alternate.dtype == torch.bfloat16
            and usual.shape == alternate.shape == recorded.shape
        ):
            raise ValueError(f"Unexpected result at {key}")
        bad = usual.view(torch.int16) != recorded.view(torch.int16)
        remaining = alternate.view(torch.int16) != recorded.view(torch.int16)
        count = int(bad.sum())
        residual = int(remaining.sum())
        row = dict(
            operation=kind,
            method="512xfma" if kind == "sp" else "64x2" if kind == "qk" else "512x13",
            elements=usual.numel(),
            different=count,
            unexplained=residual,
            newly_different=int((remaining & ~bad).sum()) if residual else 0,
            exact=residual == 0,
            sha256_native_bytes=digest(usual),
            sha256_tree_bytes=digest(alternate),
        )
        if self.reference:
            ref = self.reference["observations"][key]
            if ref["different"] != count or (
                "sha256_native_bytes" in ref and ref["sha256_native_bytes"] != row["sha256_native_bytes"]
            ):
                raise ValueError(f"Native output differs from the same-operand replay at {key}")
        for field, mask in (("first_native", bad), ("first_tree", remaining)):
            if field == "first_native" and not count or field == "first_tree" and not residual:
                continue
            flat = int(mask.flatten().int().argmax())
            idx = list(map(int, np.unravel_index(flat, recorded.shape[1:])))
            bits = [
                f"{int(x.view(torch.int16).flatten()[flat]) & 65535:04x}"
                for x in (usual, alternate, recorded)
            ]
            row[field] = dict(index=idx, native_bits=bits[0], tree_bits=bits[1], recorded_bits=bits[2])
            if (
                self.reference
                and field == "first_native"
                and (
                    ref["first_index"] != idx
                    or ref["native_bits"] != bits[0]
                    or ref["recorded_bits"] != bits[2]
                )
            ):
                raise ValueError(f"First differing value changed at {key}")
        self.observations[key] = row
        return recorded

    def norm(self, key, run):
        baseline = run()
        with patch.object(torch.Tensor, "mean", tree_mean):
            alternate = run()
        return self.compare(key, "rms", baseline, alternate)

    def report(self):
        groups = {}
        for row in self.observations.values():
            group = groups.setdefault(
                row["operation"], dict(tensors=0, elements=0, different=0, unexplained=0)
            )
            group["tensors"] += 1
            for key in ("elements", "different", "unexplained"):
                group[key] += row[key]
        return dict(
            **self.metadata,
            groups=groups,
            exact=all(row["exact"] for row in self.observations.values()),
            observations=self.observations,
        )


@torch.inference_mode()
def run(args, root=native.MODEL):
    model, metadata = native.load_model(root, args.device)
    text = model.model.language_model
    cfg = text.config
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    w = Witness(args, metadata)
    ids = torch.tensor([w.m["input_ids"]])
    if native.sha256(np.asarray(w.m["input_ids"], "<i4").tobytes()) != w.m["sha256_prompt"]:
        raise ValueError("Input ID digest mismatch")
    scale = float(np.float32(w.m["sp"]))
    w.metadata.update(sp=scale, tokens=ids.shape[1], sha256_prompt=w.m["sha256_prompt"])
    if scale:
        check_fma(args.device)
        vectors, sha = native.load_directions(args.direction, cfg, args.device)
        if sha != w.m["sha256_directions"]:
            raise ValueError("Different directions")
        w.metadata["sha256_directions"] = sha

    # Slice only the required embedding rows before the official embed_norm.
    tokens = native.media_tokens(model.config)
    media = native.recorded_media(args.folder, w.m, model.config)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for kind, features in media.items():
        mask |= ids == tokens[kind]
        field = "sha256_" + kind
        if w.reference and w.reference.get(field) != w.m[field]:
            raise ValueError(f"Different {kind} in same-operand replay")
        w.metadata[field] = w.m[field]
        media[kind] = features.to(args.device)
    key = "model.language_model.embed_tokens.weight"
    with safe_open(root / index[key], framework="pt", device="cpu") as shard:
        rows = shard.get_tensor(key)[ids.masked_fill(mask, 0)].to(args.device)

    def embedding():
        x = text.embed_tokens.embed_norm(rows)
        for kind, features in media.items():
            positions = (ids == tokens[kind])[..., None].to(args.device)
            x = x.masked_scatter(positions, features)
        return x

    x = w.norm("embed", embedding)
    if media:
        native.check_media_rows(w.m["input_ids"], x[0].cpu().view(torch.uint16).numpy(), w.m, tokens)
    pos = torch.arange(x.shape[1], device=args.device)[None]
    rope = text.rotary_emb(x, pos)
    for i, layer in enumerate(text.layers):
        p = f"layer.{i:02d}."
        # The decoder itself never runs here. Load just its tiny norm gains.
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            prefix = f"model.language_model.layers.{i}.{name}"
            native.stream_weights(getattr(layer, name), prefix, root, index, args.device)
        w.norm(p + "pre", lambda: layer.input_layernorm(x))
        qr = w.read(p + "q_raw").transpose(1, 2)
        kr = w.read(p + "k_raw").transpose(1, 2)

        def qk():
            attn = layer.self_attn
            q = attn.qk_norm(qr) * attn.qk_scale_factor
            k = attn.qk_norm(kr)
            if cfg.layer_rope_theta[i]:
                q, k = native.muse.apply_rotary_pos_emb(q, k, *rope)
            return q.transpose(1, 2), k.transpose(1, 2)

        baseline = qk()
        with patch.object(torch.Tensor, "mean", tree_mean):
            alternate = qk()
        for name, normal, tree in zip("qk", baseline, alternate):
            w.compare(p + name, "qk", normal, tree)

        o = w.read(p + "o_raw")
        mid = w.norm(p + "attn", lambda: x + layer.post_attention_layernorm(o))
        w.norm(p + "mlp_pre", lambda: layer.pre_feedforward_layernorm(mid))
        down = w.read(p + "down_raw")
        ffn = w.norm(p + "ffn", lambda: mid + layer.post_feedforward_layernorm(down))
        if scale and i:
            normal = native.project(ffn, i, vectors, scale)
            tree = native.project(ffn, i, vectors, scale, dot=tree_dot)
            x = w.compare(p + "out", "sp", normal, tree)
        else:
            x = w.read(p + "out")
            if not torch.equal(x.view(torch.int16), ffn.view(torch.int16)):
                raise ValueError(f"Residual changed without SP at {p}out")
    w.norm("final", lambda: text.norm(x)[:, -w.m["logits_rows"] :])
    return w.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument("--direction", type=Path, default=Path("direction.bin"))
    parser.add_argument("--replay", type=Path, help="same-device native_replay JSON to cross-check")
    args = parser.parse_args()
    try:
        report = run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(not report["exact"])


if __name__ == "__main__":
    sys.exit(main())
