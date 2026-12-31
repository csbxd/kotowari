"""CPU teacher-forced 2x2 control. Run from the repository root.

Use the installed Transformers decoder in eager mode, streamed one real
layer at a time. Both branches start at exactly the same BF16 embedding.
Only the residual storage / addition precision and the optional SP projection
vary. The matrices, branch inputs and outputs, KV, and LM head remain BF16.
This is a controlled comparison, not a reproduction of the service kernels.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import transformers
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerConfig,
)

from kotowari.paths import MODEL

torch.set_num_threads(10)
torch.set_float32_matmul_precision("highest")
root = MODEL
cfg = MuseGlimmerConfig.from_pretrained(root, local_files_only=True).text_config
cfg._attn_implementation = "eager"
idx = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
names = ("code", "zh", "reason")
bf, fp = torch.bfloat16, torch.float32


def tensor(key):
    with safe_open(root / idx[key], framework="pt", device="cpu") as f:
        w = f.get_tensor(key)
        assert w.dtype == bf
        return w


def load_layer(i):
    with torch.device("meta"):
        layer = muse.MuseGlimmerTextDecoderLayer(cfg, i)
    prefix = f"model.language_model.layers.{i}."
    fields = {k: tensor(prefix + k) for k in layer.state_dict()}
    layer.load_state_dict(fields, strict=True, assign=True)
    return layer.eval()


def norm_to_bf(_module, inputs, output):
    # CenteredRMSNorm computes internally in FP32 and returns its input dtype.
    # On the FP32 skip branch round only its normalized result at the same
    # boundary where the normal BF16 branch supplies the next BF16 linear.
    assert inputs[0].dtype == output.dtype == fp
    return output.bfloat16()


def apply_sp(x, v):
    # The first sample stays untouched. Use the same FP32 projection for both
    # residual formats, storing the result in the corresponding input dtype.
    h = x[1].float()
    x[1].copy_(h - (h @ v).unsqueeze(-1) * v)


def compare(a, b, tok, rows):
    a, b = a.float(), b.float()
    assert a.isfinite().all() and b.isfinite().all()
    ia, ib = a.argmax(-1), b.argmax(-1)
    changed = ia != ib
    strict = (
        changed
        & (a.amax(-1) > a.gather(1, ib[:, None]).squeeze(1))
        & (b.amax(-1) > b.gather(1, ia[:, None]).squeeze(1))
    )
    tv = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1) * 0.5
    examples = []
    for j in torch.where(changed)[0].tolist():
        fixture, offset = rows[j]
        choices = [int(ia[j]), int(ib[j])]
        examples.append(
            dict(
                fixture=fixture,
                prefix_tokens=offset + 1,
                strict=bool(strict[j]),
                ids=choices,
                text=[tok.decode([k]) for k in choices],
                left_scores=a[j, choices].tolist(),
                right_scores=b[j, choices].tolist(),
            )
        )
    return dict(
        positions=len(a),
        changed_logit_rows=int((a != b).any(-1).sum()),
        changed_argmax=int(changed.sum()),
        strict_reversals=int(strict.sum()),
        max_abs_logit_delta=(a - b).abs().max().item(),
        mean_total_variation=tv.mean().item(),
        max_total_variation=tv.max().item(),
        examples=examples,
    )


@torch.inference_mode()
def main():
    paths = [Path(f"tests/{n}.bin") for n in names]
    samples = [torch.from_numpy(np.fromfile(p, dtype="<i4")).long() for p in paths]
    rows = [(n, j) for n, ids in zip(names, samples) for j in range(len(ids))]
    pos = torch.cat([torch.arange(len(x)) for x in samples])
    seq = torch.cat([torch.full_like(x, i) for i, x in enumerate(samples)])
    assert len(pos) == 134 and max(map(len, samples)) < cfg.sliding_window
    blocked = (seq[:, None] != seq[None, :]) | (pos[:, None] < pos[None, :])
    mask = torch.zeros_like(blocked, dtype=bf).masked_fill_(blocked, -torch.inf)[None, None]
    embed = tensor("model.language_model.embed_tokens.weight")[torch.cat(samples)]
    norm = muse.MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)
    xb = norm(embed).unsqueeze(0).repeat(2, 1, 1)
    xf = xb.float()
    assert xb.dtype == bf and torch.equal(xb, xf)
    pos = pos[None]
    rotary = muse.MuseGlimmerTextRotaryEmbedding(cfg)(xb, pos)
    vbytes = Path("direction.bin").read_bytes()
    digest = hashlib.sha256(vbytes).hexdigest()
    assert digest == "82f1a21fa787cc3f733d1fcd6e1c5475b90c013294749e36b1b217a8e734c75b"
    vec = torch.from_numpy(np.frombuffer(vbytes, "<f4").copy().reshape(51, cfg.hidden_size))
    start = time.monotonic()
    for i in range(cfg.num_hidden_layers):
        layer = load_layer(i)
        inputs = dict(
            attention_mask=mask,
            position_ids=pos,
            position_embeddings=rotary if cfg.layer_rope_theta[i] else None,
        )
        xb = layer(xb, **inputs)
        layer.input_layernorm.register_forward_hook(norm_to_bf)
        layer.pre_feedforward_layernorm.register_forward_hook(norm_to_bf)
        xf = layer(xf, **inputs)
        assert xb.dtype == bf and xf.dtype == fp
        if i:
            apply_sp(xb, vec[i - 1])
            apply_sp(xf, vec[i - 1])
        else:
            assert torch.equal(xb[0], xb[1]) and torch.equal(xf[0], xf[1])
        assert xb.isfinite().all() and xf.isfinite().all()
        del layer
        if i == 0 or (i + 1) % 8 == 0 or i == cfg.num_hidden_layers - 1:
            print(
                f"Layer {i + 1}/{cfg.num_hidden_layers} in {time.monotonic() - start:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    final = muse.MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    final.load_state_dict({"weight": tensor("model.language_model.norm.weight")}, assign=True)
    features = torch.cat((final(xb), final(xf).bfloat16()))
    head = tensor("lm_head.weight")
    logits = torch.nn.functional.linear(features, head)
    logits = logits * cfg.output_multiplier
    logits = logits / cfg.final_logit_softcapping
    logits = torch.tanh(logits) * cfg.final_logit_softcapping
    assert logits.dtype == bf and logits.shape == (4, len(rows), cfg.vocab_size)
    assert not torch.cuda.is_initialized()
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    keys = ("base_bf16", "sp_bf16", "base_fp32", "sp_fp32")
    result = dict(
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        implementation=cfg._attn_implementation,
        device="cpu",
        sha256_modeling=hashlib.sha256(Path(muse.__file__).read_bytes()).hexdigest(),
        sha256_directions=digest,
        num_layers=cfg.num_hidden_layers,
        fixtures={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        token_counts={n: len(x) for n, x in zip(names, samples)},
        comparisons={},
    )
    for left, right in ((0, 2), (1, 3), (0, 1), (2, 3)):
        k = keys[left] + "_vs_" + keys[right]
        result["comparisons"][k] = compare(logits[left], logits[right], tok, rows)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
