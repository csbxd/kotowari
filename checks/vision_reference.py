"""Independent unsharded PyTorch eager BF16 operand / FP32 accumulator oracle.
Uses raster-order dense mask, grid_sample and stock layer_norm, not worker indices.
"""

import json
import math
import sys

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch.nn import functional as F

from kotowari.paths import MODEL

root = MODEL
config = json.loads((root / "config.json").read_bytes())["vision_config"]
files = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def load(name):
    name = "model.vision_" + name
    with safe_open(root / files[name], framework="pt", device="cpu") as f:
        tensor = f.get_tensor(name)
        assert tensor.dtype == torch.bfloat16
        return tensor.to(device).float()


def norm(x, prefix):
    return F.layer_norm(x, (1536,), load(prefix + ".weight"), load(prefix + ".bias"), 1e-5)


@torch.inference_mode()
def forward(probe):
    torch.manual_seed(393)

    def operand(x):
        if probe:
            x = x * (1 + (torch.rand_like(x) - 0.5) / 256)
        return x.bfloat16().float()

    def product(a, b):
        if device == "cpu":
            return a @ b
        op = torch.ops.aten.mm if a.ndim == 2 else torch.ops.aten.bmm
        return op.dtype(a.bfloat16(), b.bfloat16(), torch.float32)

    def linear(x, name, bias=False):
        out = product(operand(x), load(name + ".weight").T)
        return out + load(name + ".bias") if bias else out

    # The fixture already has dimensions divisible by 28.
    pixels = torch.from_numpy(np.array(Image.open("tests/code.png"))).float() / 255
    h, w = 12, 36
    n = h * w
    patches = (
        F.unfold((pixels.permute(2, 0, 1) - 0.5) / 0.5, kernel_size=14, stride=14)
        .T.repeat(1, 2)
        .contiguous()
    )
    assert np.array_equal(
        patches.bfloat16().view(torch.uint16).cpu().numpy().ravel(),
        np.fromfile("tests/patches.bin", "<u2"),
    )
    x = linear(patches.to(device), "tower.patch_embedder.patch_embedding")
    table = load("tower.patch_embedder.position_embedding_table.weight").T.view(1, 1536, 32, 32)
    y, u = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    grid = torch.stack(((u + 0.5) * 2 / w - 1, (y + 0.5) * 2 / h - 1), dim=-1)[None]
    pos = F.grid_sample(table, grid, align_corners=False, padding_mode="zeros", mode="bilinear")
    x = norm(x + pos.reshape(1536, n).T, "tower.ln_pre")
    freq = 10000.0 ** (-torch.arange(24, device=device).float() / 24)
    xy = torch.stack((u, y), dim=-1).reshape(n, 2) + 1
    angles = (xy[..., None] * freq).reshape(n, 1, 48)

    def rope(z):
        a, b = z.chunk(2, dim=-1)
        return torch.cat((a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()), -1)

    local = (xy - 1) // 32
    mask = (local[:, None] != local[None, :]).any(-1)
    for i, kind in enumerate(config["layer_types"]):
        base = f"tower.layers.{i}."
        a = norm(x, base + "norm1")
        q, k, v = [linear(a, base + "attn." + p + "_proj", True).reshape(n, 16, 96) for p in "qkv"]
        q, k, v = [operand(t).transpose(0, 1) for t in (rope(q), rope(k), v)]
        score = product(q, k.transpose(1, 2)) / math.sqrt(96)
        if kind == "window_attention":
            score.masked_fill_(mask, -torch.inf)
        att = product(operand(score.softmax(-1)), v)
        x = x + linear(att.transpose(0, 1).reshape(n, 1536), base + "attn.proj", True)
        mid = F.gelu(linear(norm(x, base + "norm2"), base + "mlp.fc1", True))
        x = x + linear(mid, base + "mlp.fc2", True)
        if i % 10 == 9:
            print("probe", probe, "layer", i, "rms", x.square().mean().sqrt().item(), flush=True)
    x = (
        norm(x, "tower.ln_post")
        .view(h // 2, 2, w // 2, 2, 1536)
        .permute(0, 2, 4, 1, 3)
        .reshape(-1, 6144)
    )
    for name in ("adapter.fc1", "adapter.fc2"):
        x = F.gelu(linear(x, name))
    x = F.rms_norm(linear(x, "projection"), (6656,), eps=1e-5)
    assert x.isfinite().all()
    x.cpu().numpy().tofile("tests/visual." + ("probe" if probe else "ref"))


forward(False)
forward(True)
