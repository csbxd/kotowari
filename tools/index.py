"""Generate a byte-offset manifest, checking every text tensor before CUDA runs."""

import json
import struct

from kotowari.paths import MODEL as root

if not __debug__:
    raise RuntimeError("Tensor validation requires Python assertions")
if any(c.isspace() for c in str(root)):
    raise ValueError("The native index format requires a model path without whitespace")

c = json.loads((root / "config.json").read_bytes())["text_config"]
for k, v in dict(
    vocab_size=202048,
    hidden_size=6656,
    intermediate_size=19968,
    num_attention_heads=32,
    num_key_value_heads=2,
    head_dim=128,
    num_hidden_layers=52,
    sliding_window=2048,
    layer_types=["sliding_attention"] * 3 + ["full_attention"],
    layer_rope_theta=[500000] * 3 + [0],
    qk_scale_factor=3.87,
    rms_norm_eps=1e-5,
    post_norm_eps=1e-8,
    output_multiplier=0.19611613513818404,
    final_logit_softcapping=20.0,
    max_position_embeddings=1048576,
).items():
    assert c[k] == (v * 13 if isinstance(v, list) else v), k
meta = {}
for path in sorted(root.glob("model-*.safetensors")):
    with path.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(length))
        for name, w in h.items():
            if name.startswith("model.language_model.") or name == "lm_head.weight":
                assert name not in meta and w["dtype"] == "BF16"
                meta[name] = (path, length + 8, w)


def take(name, n, k):
    p, b, w = meta.pop(name + ".weight")
    a, z = w["data_offsets"]
    assert z - a == 2 * n * k and w["shape"] == ([k] if n == 1 else [n, k]) and z + b <= p.stat().st_size
    print(p, b + a, n, k)


prefix = "model.language_model."
take(prefix + "embed_tokens", 202048, 6656)
take(prefix + "norm", 1, 6656)
for i in range(52):
    l = prefix + f"layers.{i}."
    for name in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ):
        take(l + name, 1, 6656)
    for name, n in zip("q k v gate".split(), [4096, 256, 256, 4096]):
        take(l + "self_attn." + name + "_proj", n, 6656)
    take(l + "self_attn.o_proj", 6656, 4096)
    for p in ["gate", "up"]:
        take(l + "mlp." + p + "_proj", 19968, 6656)
    take(l + "mlp.down_proj", 6656, 19968)
take("lm_head", 202048, 6656)
assert not meta
