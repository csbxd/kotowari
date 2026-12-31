import json
import struct

from kotowari.paths import MODEL

if not __debug__:
    raise RuntimeError("Tensor validation requires Python assertions")

root = MODEL / "DFlash-2"
c = json.loads((root / "config.json").read_bytes())
assert c["dflash_config"]["target_layer_ids"] == [1, 13, 25, 37, 49]
assert c["dflash_config"]["mask_token_id"] == 201818 and c["sliding_window"] == 2048
file = root / "model.safetensors"
with file.open("rb") as f:
    length = struct.unpack("<Q", f.read(8))[0]
    meta = json.loads(f.read(length))


def take(name, *shape):
    w = meta.pop(name)
    assert w["shape"] == list(shape) and w["dtype"] == "BF16"
    a, z = w["data_offsets"]
    k = shape[-1]
    n = (z - a) // (2 * k)
    assert n * k * 2 == z - a
    print(file, length + 8 + a, n, k)


H = 6656
take("fc.weight", H, H * 5)
take("hidden_norm.weight", H)
take("norm.weight", H)
for i in range(5):
    l = f"layers.{i}."
    for j, p in enumerate(["attention", "mlp"]):
        take(l + ("input_layernorm" if not j else "post_attention_layernorm") + ".weight", H)
        take(l + p + "_conv.base_kernel", 2, 2, H)
        take(l + p + "_conv.kernel_projection.weight", 1664, H)
    for p in "qk":
        take(l + "self_attn." + p + "_norm.weight", 128)
    for p, n in [("q", 4096), ("k", 1024), ("v", 1024)]:
        take(l + "self_attn." + p + "_proj.weight", n, H)
    take(l + "self_attn.o_proj.weight", H, 4096)
    for p in ["gate", "up"]:
        take(l + "mlp." + p + "_proj.weight", 19968, H)
    take(l + "mlp.down_proj.weight", H, 19968)
take("candidate_selector.hidden_projection.weight", 256, H)
for p in ["predecessor", "successor"]:
    take("candidate_selector." + p + "_codebook", 202048, 256)
assert not (meta.keys() - {"__metadata__"})
