"""Independent (unsharded) eager torch evaluator for the text backbone.
Work one layer at a time directly from HF safetensors. Match the engine's
BF16 tensor boundaries and FP32 residuals, but use explicit dense attention.
"""

import json
import math
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

from kotowari.paths import MODEL

root = MODEL
device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
BF = torch.bfloat16
files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
prefix = "model.language_model."


def get(name, idx=None):
    name = ("" if name == "lm_head" else prefix) + name + ".weight"
    with safe_open(root / files[name], framework="pt", device="cpu") as f:
        x = f.get_tensor(name)
        assert x.dtype == BF
        if idx is not None:
            x = x[idx]
        return x.to(device)


def dense(x, name):
    # promote represented BF16 operands exactly and do an ordinary FP32 matmul
    return x.bfloat16().float() @ get(name).float().T


def rms(x, name=None, eps=1e-5, center=True):
    x = x.float()
    z = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    if name:
        z = z * (get(name).float() + float(center))
    return z


samples = {k: np.fromfile("tests/" + k + ".bin", dtype="<i4") for k in ("code", "zh", "reason")}
sp = bool(os.getenv("SP"))
if sp:
    from kotowari.paths import DIRECTION

    # Independently read the contiguous F32 payload and normalize in torch FP64.
    raw = np.fromfile(DIRECTION, dtype="<f4")[-51 * 6656 :].reshape(51, 6656)
    vec = torch.nn.functional.normalize(torch.from_numpy(raw).double(), dim=-1).float().to(device)
if os.getenv("IMAGE"):
    name = "visual-answer" if os.getenv("TEACHER") else "visual"
    samples = {name: np.fromfile("tests/" + name + ".bin", dtype="<i4")}
lengths = [len(x) for x in samples.values()]
idx = torch.from_numpy(np.concatenate(list(samples.values()))).long()
T = len(idx)
pos = torch.cat([torch.arange(n, device=device) for n in lengths])
group = torch.arange(len(lengths), device=device).repeat_interleave(torch.tensor(lengths, device=device))
mask = (group[:, None] != group[None, :]) | (pos[:, None] < pos[None, :])
theta = pos[:, None] * torch.tensor([1 / 500000.0 ** (i / 64.0) for i in range(64)], device=device)
cos, sin = theta.cos()[:, None], theta.sin()[:, None]


def rotate(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


@torch.inference_mode()
def run():
    x = rms(get("embed_tokens", idx))
    if os.getenv("IMAGE"):
        x[idx.to(device) == 200092] = torch.from_numpy(
            np.fromfile("tests/visual.ref", dtype="<f4").reshape(-1, 6656)
        ).to(device)
    for i in range(52):
        l = f"layers.{i}."
        z = rms(x, l + "input_layernorm")

        def proj(p):
            return dense(z, l + "self_attn." + p + "_proj").reshape(T, -1, 128)

        q, k, v = rms(proj("q")) * 3.87, rms(proj("k")), proj("v")
        if i % 4 != 3:
            q, k = rotate(q), rotate(k)

        def heads(t):
            return t.bfloat16().float().transpose(0, 1)

        q = heads(q)
        k = heads(k).repeat_interleave(16, dim=0)
        v = heads(v).repeat_interleave(16, dim=0)
        scores = (q @ k.transpose(1, 2)) / math.sqrt(128)
        scores.masked_fill_(mask, float("-inf"))
        prob = torch.softmax(scores, dim=-1)
        a = (prob.bfloat16().float() @ v).bfloat16().float().transpose(0, 1)
        att = (a * proj("gate").sigmoid()).reshape(T, -1)
        x = x + rms(dense(att, l + "self_attn.o_proj"), l + "post_attention_layernorm", 1e-8)
        z = rms(x, l + "pre_feedforward_layernorm")
        product = torch.nn.functional.silu(dense(z, l + "mlp.gate_proj")) * dense(z, l + "mlp.up_proj")
        x = x + rms(dense(product, l + "mlp.down_proj"), l + "post_feedforward_layernorm", 1e-8)
        if sp and i:
            v = vec[i - 1]
            x = x - (x @ v)[:, None] * v
        assert x.isfinite().all()
        if i % 10 == 0:
            print(i, x.std().item(), flush=True)
    y = dense(rms(x, "norm", center=False), "lm_head")
    y = 20 * torch.tanh(y * 0.19611613513818404 / 20)
    for name, values in zip(samples, y.split(lengths)):
        values.cpu().numpy().tofile("tests/" + name + (".sp" if sp else "") + ".torch")


run()
