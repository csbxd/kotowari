"""Validate checkpoint-specific layouts and prepare two local worker inputs."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from kotowari.paths import DIRECTION
from kotowari.paths import MODEL as BF

if not __debug__:
    raise RuntimeError("Tensor validation requires Python assertions")


def directions():
    raw = DIRECTION.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "9665431790c4797100c66a4c48a0e548ee8cb06e43db078e3841bfbdd9d165fe"
    ):
        raise ValueError("unrecognized GGUF")
    # This pinned GGUF v3 has three metadata entries.
    assert struct.unpack_from("<4sIQQ", raw) == (b"GGUF", 3, 51, 3)
    start = len(raw) - 51 * 6656 * 4
    at = raw.index(b"direction.1") - 8
    rows = []
    for i in range(1, 52):
        (n,) = struct.unpack_from("<Q", raw, at)
        at += 8
        assert raw[at : at + n] == f"direction.{i}".encode()
        at += n
        nd, h, t, off = struct.unpack_from("<IQIQ", raw, at)
        at += 24
        assert (nd, h, t, off) == (1, 6656, 0, (i - 1) * 6656 * 4)
        v = np.frombuffer(raw, "<f4", 6656, start + off).astype(np.float64)
        rows.append(v / np.linalg.norm(v))
    assert (at + 31) // 32 * 32 == start and np.isfinite(rows).all()
    return np.asarray(rows, dtype="<f4")


def manifest():
    conf = json.loads((BF / "config.json").read_bytes())
    c = conf["vision_config"]
    proc = json.loads((BF / "processor_config.json").read_bytes())["image_processor"]
    assert conf["image_token_id"] == 200092 and conf["projector_hidden_act"] == "gelu"
    for k, v in {
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 50,
        "num_attention_heads": 16,
        "layer_norm_eps": 1e-5,
        "patch_size": 14,
        "patch_temporal": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "merge_size": 2,
        "use_ij_pos_encoding": True,
        "hidden_act": "gelu",
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    }.items():
        assert c[k] == v, k
    assert len(c["layer_types"]) == 50 and set(c["layer_types"]) == {
        "window_attention",
        "full_attention",
    }
    for k, v in {
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "max_image_tokens": 4096,
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "resample": 1,
        "rescale_factor": 1 / 255,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
    }.items():
        assert proc[k] == v, k
    meta = {}
    for path in sorted(BF.glob("model-*.safetensors")):
        with path.open("rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            for name, w in json.loads(f.read(size)).items():
                if name.startswith("model.vision_"):
                    assert name not in meta
                    meta[name] = (path, size + 8, w)
    assert len(meta) == 809
    lines = []

    def emit(name, n, k, bias=False):
        for suf, shape in [("weight", [n, k] if k else [n])] + ([("bias", [n])] if bias else []):
            p, b, w = meta.pop("model.vision_" + name + "." + suf)
            a, z = w["data_offsets"]
            assert (
                w["dtype"] == "BF16"
                and w["shape"] == shape
                and z - a == 2 * np.prod(shape)
                and b + z <= p.stat().st_size
            )
            lines.append(f"{p} {b + a} {shape[0]} {shape[1] if len(shape) > 1 else 1}")

    emit("tower.patch_embedder.patch_embedding", 1536, 1176)
    emit("tower.patch_embedder.position_embedding_table", 1024, 1536)
    emit("tower.ln_pre", 1536, 0, True)
    for i, kind in enumerate(c["layer_types"]):
        lines.append(str(int(kind == "full_attention")))
        prefix = f"tower.layers.{i}."
        emit(prefix + "norm1", 1536, 0, True)
        for key in ["q_proj", "k_proj", "v_proj", "proj"]:
            emit(prefix + "attn." + key, 1536, 1536, True)
        emit(prefix + "norm2", 1536, 0, True)
        emit(prefix + "mlp.fc1", 8960, 1536, True)
        emit(prefix + "mlp.fc2", 1536, 8960, True)
    emit("tower.ln_post", 1536, 0, True)
    emit("adapter.fc1", 4096, 6144)
    emit("adapter.fc2", 4096, 4096)
    emit("projection", 6656, 4096)
    assert not meta
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = directions()
    index = manifest()
    data.tofile("direction.bin.tmp")
    Path("direction.bin.tmp").replace("direction.bin")
    Path("vision.idx.new").write_text(index)
    Path("vision.idx.new").replace("vision.idx")
