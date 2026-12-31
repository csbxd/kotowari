"""Read-only CPU controls for the two numerical contracts.

Run from the repository root with PyTorch, NumPy and safetensors. No
server, GPU or use of client inputs. These are isolated formula comparisons,
not captured activations from either deployed GPU implementation.
"""

import hashlib
import json
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from safetensors import safe_open

from kotowari.paths import DIRECTION, MODEL

torch.set_num_threads(4)
torch.set_float32_matmul_precision("highest")
root = MODEL
config = json.loads((root / "config.json").read_bytes())["text_config"]
index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
eps = config["rms_norm_eps"]


def weight(key, rows=None):
    key = "model.language_model." + key + ".weight"
    with safe_open(root / index[key], framework="pt", device="cpu") as f:
        w = f.get_tensor(key)
        assert w.dtype == torch.bfloat16
        return (w if rows is None else w[rows]).float()


def rms(x, key=None, epsilon=eps):
    z = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon)
    return z if key is None else z * (weight(key) + 1)


def bf(x):
    return x.bfloat16().float()


def compare(x, y):
    assert torch.isfinite(x).all() and torch.isfinite(y).all() and x.shape == y.shape
    delta = (x - y).abs()
    return dict(
        changed=int((x != y).sum()),
        elements=x.numel(),
        affected_rows=int((x != y).any(-1).sum()),
        rows=len(x),
        max_abs=delta.max().item(),
        rms=delta.square().mean().sqrt().item(),
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def softmax_example():
    # Two positions in one tile. Start just after exp, using identical,
    # exactly representable numbers. There is only one addition per sum.
    w = torch.tensor([1.0, 0.5])
    v = torch.tensor([1.0, 1 / 128])
    denom = w[0] + w[1]
    p = bf(w / denom)
    early = bf(p[0] * v[0] + p[1] * v[1])
    late = bf((bf(w[0]) * v[0] + bf(w[1]) * v[1]) / denom)
    assert early.item() != late.item()
    return dict(
        exp_weights=w.tolist(),
        values=v.tolist(),
        normalize_before_cast=early.item(),
        normalize_after_pv=late.item(),
    )


def vectors():
    blob = DIRECTION.read_bytes()
    assert sha(blob) == "9665431790c4797100c66a4c48a0e548ee8cb06e43db078e3841bfbdd9d165fe"
    v = np.frombuffer(blob, "<f4")[-51 * 6656 :].reshape(51, 6656).astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    control = v.astype("<f4")
    assert control.tobytes() == Path("direction.bin").read_bytes()
    return torch.from_numpy(control)


@torch.inference_mode()
def main():
    # Same short teacher-forced positions and FP32 residual graph as reference.py.
    paths = [Path(f"tests/{name}.bin") for name in ("code", "zh", "reason")]
    ids = [torch.from_numpy(np.fromfile(p, dtype="<i4")).long() for p in paths]
    assert max(map(len, ids)) <= config["sliding_window"]
    assert config["num_hidden_layers"] == 52 and config["head_dim"] == 128
    pos = torch.cat([torch.arange(len(row)) for row in ids])
    seq = torch.cat([torch.full_like(row, n) for n, row in enumerate(ids)])
    mask = (seq[:, None] != seq[None, :]) | (pos[:, None] < pos[None, :])
    phase = pos[:, None] * torch.tensor([1 / 500000.0 ** (j / 64) for j in range(64)])
    cos, sin = phase.cos()[:, None], phase.sin()[:, None]

    def rotate(z):
        a, b = z.chunk(2, -1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

    directions = vectors()
    x = rms(weight("embed_tokens", torch.cat(ids)))
    gain = weight("layers.0.input_layernorm") + 1
    report = dict(
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        fixtures={p.name: sha(p.read_bytes()) for p in paths},
        epsilon=eps,
        unit_vectors_sha256=sha(directions.numpy().tobytes()),
        single_vs_double_rms_bf16=compare(bf(x * gain), bf(rms(x) * gain)),
        softmax_two_position_example=softmax_example(),
        sp_layers=[],
    )

    for i, kind in enumerate(config["layer_types"]):
        prefix = f"layers.{i}."
        attn = prefix + "self_attn."

        def linear(z, key):
            return bf(z) @ weight(key + "_proj").T

        h = rms(x, prefix + "input_layernorm")

        def project(name):
            return linear(h, attn + name).reshape(len(pos), -1, 128)

        q = rms(project("q")) * config["qk_scale_factor"]
        k, v = rms(project("k")), project("v")
        if kind == "sliding_attention":
            q, k = rotate(q), rotate(k)
        else:
            assert kind == "full_attention"
        q = bf(q).transpose(0, 1)
        k = bf(k).transpose(0, 1).repeat_interleave(16, 0)
        v = bf(v).transpose(0, 1).repeat_interleave(16, 0)
        scores = (q @ k.transpose(1, 2)) / math.sqrt(128)
        prob = torch.softmax(scores.masked_fill(mask, -math.inf), -1)
        a = bf(bf(prob) @ v).transpose(0, 1) * project("gate").sigmoid()
        post = config["post_norm_eps"]
        x = x + rms(linear(a.flatten(1), attn + "o"), prefix + "post_attention_layernorm", post)
        h = rms(x, prefix + "pre_feedforward_layernorm")
        mlp = prefix + "mlp."
        product = torch.nn.functional.silu(linear(h, mlp + "gate")) * linear(h, mlp + "up")
        x = x + rms(linear(product, mlp + "down"), prefix + "post_feedforward_layernorm", post)
        if i:
            # Only round the input to the alternate projection. Compare both
            # at a common BF16 output boundary. Never feed the alternate back.
            vec = directions[i - 1]
            rounded = bf(x)
            alpha, beta = x @ vec, rounded @ vec
            target = x - alpha[:, None] * vec
            alternate = rounded - beta[:, None] * vec
            report["sp_layers"].append(
                dict(
                    layer=i,
                    changed_dot_products=int((alpha != beta).sum()),
                    **compare(bf(target), bf(alternate)),
                )
            )
            x = target

    assert len(report["sp_layers"]) == 51 and not torch.cuda.is_initialized()
    report["sp_totals"] = {
        k: sum(row[k] for row in report["sp_layers"])
        for k in ("changed_dot_products", "changed", "elements", "affected_rows", "rows")
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
