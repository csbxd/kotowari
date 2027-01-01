"""Trace the pinned Transformers BF16 forward pass with one resident decoder layer.

python -m checks.native_text --device cuda:0 --out validation/hf tests/code.bin
python -m checks.native_text --device cuda:0 --out validation/sp --sp tests/code.bin
python -m checks.native_text --out validation/local --replay validation/merged --layer 3 tests/code.bin

Each prompt is a little-endian int32 file. Multiple prompts use Transformers'
packed attention masks with positions restarting at zero. Use one per invocation
to match a standalone GEMM shape. All tensors are raw little-endian BF16 in
token order, without the singleton batch dimension. Supply normalized BF16
features in placeholder order, separately for images and videos.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

from checks.compare_traces import MEDIA, check_media_rows, unique
from checks.paths import MODEL

MODELING_SHA256 = "2dd688c837bb0ec1f2dd968edaf440953d15b3121e58b1b097c6d78bbdc65399"
BF16 = torch.bfloat16
LAYER_OBSERVATIONS = 19
FINAL_KEYS = ("final", "raw_logits", "logits")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def bf16(data, shape):
    if len(data) != 2 * np.prod(shape):
        raise ValueError(f"Expected BF16 shape {shape}, got {len(data)} bytes")
    bits = np.frombuffer(data, "<u2")
    if np.any((bits & 0x7F80) == 0x7F80):
        raise ValueError("Non-finite BF16 input")
    return torch.from_numpy(bits.copy()).view(BF16).reshape(shape)


def media_tokens(config):
    tokens = {kind: getattr(config, kind + "_token_id") for kind in MEDIA}
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("Image and video placeholders must be distinct")
    return tokens


def feature_data(path, kind, shape):
    """Bind an official normalized.bf16 to its capture when the sidecar is present."""
    data = path.read_bytes()
    sidecar = path.with_name("manifest.json")
    if path.name == "normalized.bf16" and sidecar.is_file():
        src = json.loads(sidecar.read_bytes(), object_pairs_hook=unique)
        if "image_grid_thw" in src or "video_grid_thw" in src:
            if kind + "_grid_thw" not in src or src["shapes"].get(path.name) != shape:
                raise ValueError(f"Wrong {kind} capture type or shape")
            # Earlier still-image captures published shapes but no tensor digests.
            if kind == "video" or "sha256_tensors" in src:
                if src.get("sha256_tensors", {}).get(path.name) != sha256(data):
                    raise ValueError(f"Wrong {kind} capture digest")
    return data


def recorded_media(folder, manifest, config, supplied=None):
    """Validate captured features, or explicit external inputs for an HF self-check."""
    media = {}
    for kind, token in media_tokens(config).items():
        name = kind + ".bf16"
        source = getattr(supplied, kind) if supplied is not None else None
        count = manifest["input_ids"].count(token)
        digest = manifest.get("sha256_" + kind)
        if not count:
            if (
                source
                or digest is not None
                or name in manifest["shapes"]
                or name in manifest.get("sha256_tensors", {})
                or (folder / name).exists()
            ):
                raise ValueError(f"Unexpected {kind} features without placeholders")
            continue
        shape = [count, config.text_config.hidden_size]
        if "derived" in manifest or name in manifest["shapes"]:
            if manifest["shapes"].get(name) != shape or manifest["sha256_tensors"].get(name) != digest:
                raise ValueError(f"Invalid {kind} shape or digest")
            data = (folder / name).read_bytes()
            if source and feature_data(source, kind, shape) != data:
                raise ValueError(f"Different external {kind} features")
        else:
            data = feature_data(source or folder / name, kind, shape)
        if sha256(data) != digest:
            raise ValueError(f"Wrong {kind} features")
        media[kind] = bf16(data, shape)
    return media


class Trace:
    """Split observations into per-prompt files. Record the exact replay inputs."""

    def __init__(self, args, config, scale):
        self.tokens = media_tokens(config)
        text = config.text_config
        self.device = args.device
        self.hidden = text.hidden_size
        self.paths = []
        self.manifests = []
        self.lengths = []
        self.logits_rows = []
        self.replay = args.replay
        self.sources = []
        self.single_layer = args.layer
        self.layers = text.num_hidden_layers
        tokens = []
        for path in args.prompts:
            data = path.read_bytes()
            ids = np.frombuffer(data, "<i4")
            if not len(ids) or ids.min() < 0 or ids.max() >= text.vocab_size:
                raise ValueError(f"Invalid token IDs in {path}")
            if len(ids) > text.max_position_embeddings:
                raise ValueError(f"Prompt exceeds the context window: {path}")
            manifest = dict(
                input_ids=ids.tolist(),
                sha256_prompt=sha256(data),
                sp=scale,
                shapes={},
                sha256_tensors={},
                logits_rows=min(len(ids), args.tail or len(ids)),
                replay_sha256=None,
            )
            if args.replay:
                folder = args.replay / path.stem
                previous = json.loads((folder / "manifest.json").read_bytes(), object_pairs_hook=unique)
                if (
                    previous["input_ids"] != manifest["input_ids"]
                    or previous.get("sha256_prompt", manifest["sha256_prompt"]) != manifest["sha256_prompt"]
                    or float(np.float32(previous["sp"])) != scale
                ):
                    raise ValueError(f"Replay token IDs or SP strength mismatch for {path}")
                if "derived" in previous:
                    recorded_media(folder, previous, config)
                for kind, token in self.tokens.items():
                    if token in manifest["input_ids"]:
                        manifest["sha256_" + kind] = previous["sha256_" + kind]
                self.sources.append(previous)
                manifest["replay_sha256"] = {}
            self.paths.append(args.out / path.stem)
            self.manifests.append(manifest)
            self.lengths.append(len(ids))
            self.logits_rows.append(manifest["logits_rows"])
            tokens.append(torch.tensor(ids, dtype=torch.long))
        self.ids = torch.cat(tokens)[None].to(self.device)
        self.positions = torch.cat([torch.arange(n) for n in self.lengths])[None].to(self.device)
        self.keep = args.tail
        if args.tail and len(tokens) > 1:
            # The official LM forward accepts an index tensor as logits_to_keep.
            ends = np.cumsum(self.lengths)
            self.keep = torch.cat(
                [torch.arange(end - n, end) for end, n in zip(ends, self.logits_rows)]
            ).to(self.device)
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Prompt filenames must have unique stems")
        for folder in self.paths:
            folder.mkdir(mode=0o700, parents=True, exist_ok=False)

    def write(self, key, value):
        name = key + ".bf16"
        if key == "final":
            value = value[:, -self.keep :] if isinstance(self.keep, int) else value[:, self.keep]
        lengths = self.logits_rows if key in FINAL_KEYS else self.lengths
        if value.dtype != BF16 or value.shape[:2] != (1, sum(lengths)):
            raise ValueError(f"Unexpected {name}: {value.shape} {value.dtype}")
        bits = value[0].contiguous().cpu().view(torch.uint16).numpy()
        if np.any((bits & 0x7F80) == 0x7F80):
            raise FloatingPointError(f"Non-finite values in {name}")
        offset = 0
        for n, folder, manifest in zip(lengths, self.paths, self.manifests):
            values = bits[offset : offset + n]
            if key == "embed":
                check_media_rows(manifest["input_ids"], values, manifest, self.tokens)
            values.tofile(folder / name)
            manifest["shapes"][name] = list(values.shape)
            manifest["sha256_tensors"][name] = sha256(values)
            offset += n

    def read(self, key):
        name = key + ".bf16"
        rows = []
        for n, folder, manifest, source in zip(self.lengths, self.paths, self.manifests, self.sources):
            if source["shapes"].get(name) != [n, self.hidden]:
                raise ValueError(f"Incorrect replay shape for {folder.name}/{name}")
            data = (self.replay / folder.name / name).read_bytes()
            digest = sha256(data)
            if "sha256_tensors" in source and source["sha256_tensors"].get(name) != digest:
                raise ValueError(f"Replay bytes do not match manifest for {folder.name}/{name}")
            manifest["replay_sha256"][name] = digest
            value = bf16(data, (n, self.hidden))
            if key == "embed":
                check_media_rows(
                    manifest["input_ids"], value.view(torch.uint16).numpy(), manifest, self.tokens
                )
            rows.append(value)
        return torch.cat(rows)[None].to(self.device)

    def media(self, args):
        media = {}
        for kind, token in self.tokens.items():
            path = getattr(args, kind)
            counts = [m["input_ids"].count(token) for m in self.manifests]
            if bool(sum(counts)) != bool(path):
                raise ValueError(f"Expected {sum(counts)} {kind} feature rows, got {path}")
            if path:
                data = feature_data(path, kind, [sum(counts), self.hidden])
                features = bf16(data, (sum(counts), self.hidden))
                media[kind] = muse.BaseModelOutputWithPooling(pooler_output=(features,))
                offset = 0
                for count, manifest in zip(counts, self.manifests):
                    size = count * self.hidden * 2
                    if size:
                        digest = sha256(data[offset : offset + size])
                        if self.replay and manifest["sha256_" + kind] != digest:
                            raise ValueError(f"Replay {kind} features differ")
                        manifest["sha256_" + kind] = digest
                    offset += size
        return media

    def finish(self, metadata):
        for folder, manifest in zip(self.paths, self.manifests):
            expected = (
                LAYER_OBSERVATIONS
                if self.single_layer is not None
                else self.layers * LAYER_OBSERVATIONS + 4
            )
            if len(manifest["shapes"]) != expected:
                raise RuntimeError(f"Incomplete native trace for {folder}")
            manifest.update(metadata)
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def stream_weights(module, prefix, root, index, device):
    """Materialize only the current module. Keep checkpoint dtypes with assign=True."""

    def load(module, _args):
        weights = {}
        for field in module.state_dict():
            key = prefix + "." + field
            with safe_open(root / index[key], framework="pt", device="cpu") as shard:
                value = shard.get_tensor(key)
                if value.dtype != BF16:
                    raise TypeError(f"{key} is {value.dtype}, expected BF16")
                weights[field] = value.to(device)
        module.load_state_dict(weights, strict=True, assign=True)

    def release(module, _args, _output):
        module.to_empty(device="meta")

    module.register_forward_pre_hook(load)
    module.register_forward_hook(release)


def load_directions(path, config, device):
    data = path.read_bytes()
    vectors = torch.from_numpy(np.frombuffer(data, "<f4").copy()).reshape(
        config.num_hidden_layers - 1, config.hidden_size
    )
    if not torch.isfinite(vectors).all():
        raise ValueError("Invalid SP directions")
    return vectors.to(device), sha256(data)


def project(x, i, directions, scale, *, dot=None):
    if not i or not scale:
        return x
    h, v = x.float(), directions[i - 1]
    score = h @ v if dot is None else dot(h, v)
    return (h - (score * scale).unsqueeze(-1) * v).to(x.dtype)


def observe_layer(layer, i, trace, directions, scale):
    prefix = f"layer.{i:02d}."

    def start(_module, inputs):
        if i == 0:
            # After the native image/video placeholder merge.
            trace.write("embed", inputs[0])
        if trace.replay:
            return (trace.read("embed" if not i else f"layer.{i - 1:02d}.out"),)

    def end(_module, _inputs, x):
        trace.write(prefix + "ffn", x)
        x = project(x, i, directions, scale)
        trace.write(prefix + "out", x)
        return x

    def observe(module, key, *, before=False, heads=False):
        def capture(_module, inputs, output):
            value = inputs[0] if before else output
            if heads:
                value = value.unflatten(-1, (-1, layer.self_attn.head_dim))
            trace.write(prefix + key, value)

        module.register_forward_hook(capture)

    if trace.single_layer is None:
        layer.register_forward_pre_hook(start)
    layer.register_forward_hook(end)
    observe(layer.input_layernorm, "pre")
    for name in ("q", "k", "v", "gate"):
        observe(getattr(layer.self_attn, name + "_proj"), name + "_raw", heads=True)
    observe(layer.self_attn.o_proj, "gated", before=True)
    observe(layer.self_attn.o_proj, "o_raw")
    observe(layer.pre_feedforward_layernorm, "attn", before=True)
    observe(layer.pre_feedforward_layernorm, "mlp_pre")
    observe(layer.mlp.gate_proj, "gate")
    observe(layer.mlp.up_proj, "up")
    observe(layer.mlp.down_proj, "down_in", before=True)
    observe(layer.mlp.down_proj, "down_raw")


def observe_attention(trace):
    # The post-RoPE tensors and pre-gate context don't cross an nn.Module boundary.
    eager = muse.eager_attention_forward

    def capture(module, query, key, value, *args, **kwargs):
        prefix = f"layer.{module.layer_idx:02d}."
        for name, x in zip("qkv", (query, key, value)):
            trace.write(prefix + name, x.transpose(1, 2))
        output = eager(module, query, key, value, *args, **kwargs)
        trace.write(prefix + "context", output[0])
        return output

    return patch.object(muse, "eager_attention_forward", capture)


def load_model(root, device):
    digest = sha256(Path(muse.__file__).read_bytes())
    if transformers.__version__ != "5.19.0" or digest != MODELING_SHA256:
        raise RuntimeError("Expected the unmodified Transformers 5.19.0 Muse Glimmer implementation")
    if sys.byteorder != "little":
        raise RuntimeError("Trace files require a little-endian host")
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    config = MuseGlimmerConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = "eager"
    cfg = config.text_config
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    metadata = dict(
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        sha256_modeling=digest,
        sha256_config=sha256((root / "config.json").read_bytes()),
        sha256_index=sha256(index_bytes),
        device=str(device),
        implementation="eager",
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        allow_bf16_reduced_precision_reduction=(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            if device.type == "cuda"
            else None
        ),
    )

    # Only parameters are loaded from the checkpoint. Recreate the two
    # non-persistent rotary buffers on CPU as in native BF16 model loading.
    with torch.device("meta"):
        model = muse.MuseGlimmerForConditionalGeneration(config).eval()
    text = model.model.language_model
    text.rotary_emb = muse.MuseGlimmerTextRotaryEmbedding(cfg).eval()
    if text.config._attn_implementation != "eager":
        raise RuntimeError("Transformers did not select eager attention")
    stream_weights(text.embed_tokens, "model.language_model.embed_tokens", root, index, device)
    stream_weights(text.norm, "model.language_model.norm", root, index, device)
    stream_weights(model.lm_head, "lm_head", root, index, device)
    for i, layer in enumerate(text.layers):
        stream_weights(layer, f"model.language_model.layers.{i}", root, index, device)
    return model, metadata


@torch.inference_mode()
def run(args, root=MODEL):
    model, metadata = load_model(root, args.device)
    text = model.model.language_model
    cfg = text.config
    if args.layer is not None and not 0 <= args.layer < cfg.num_hidden_layers:
        raise ValueError("Invalid layer index")
    scale = float(np.float32(args.strength)) if args.sp else 0.0
    trace = Trace(args, model.config, scale)
    metadata.update(packed_lengths=trace.lengths, layer=args.layer)
    vectors = None
    if scale:
        vectors, metadata["sha256_directions"] = load_directions(args.direction, cfg, args.device)

    for i, layer in enumerate(text.layers):
        if args.layer is None or args.layer == i:
            observe_layer(layer, i, trace, vectors, scale)

    if args.layer is not None:
        # A targeted replay uses the very same official masks, rotary helper and
        # decoder. No other decoder or LM head needs to run.
        i = args.layer
        x = trace.read("embed" if not i else f"layer.{i - 1:02d}.out")
        make_mask = (
            muse.create_sliding_window_causal_mask
            if cfg.layer_types[i] == "sliding_attention"
            else muse.create_causal_mask
        )
        mask = make_mask(
            config=cfg,
            inputs_embeds=x,
            attention_mask=None,
            past_key_values=None,
            position_ids=trace.positions,
        )
        rope = text.rotary_emb(x, trace.positions) if cfg.layer_rope_theta[i] else None
        with observe_attention(trace):
            text.layers[i](x, attention_mask=mask, position_ids=trace.positions, position_embeddings=rope)
    else:
        if trace.replay:
            last = f"layer.{cfg.num_hidden_layers - 1:02d}.out"
            text.norm.register_forward_pre_hook(lambda _m, _a: (trace.read(last),))
        text.norm.register_forward_hook(lambda _m, _a, y: trace.write("final", y))
        model.lm_head.register_forward_hook(lambda _m, _a, y: trace.write("raw_logits", y))

        with observe_attention(trace):
            result = model(
                input_ids=trace.ids,
                position_ids=trace.positions,
                mm_encoder_outputs=trace.media(args),
                logits_to_keep=trace.keep,
                use_cache=False,
                return_dict=True,
            )
        trace.write("logits", result.logits)
    trace.finish(metadata)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("prompts", nargs="+", type=Path)
    parser.add_argument(
        "--out", type=Path, required=True, help="parent of new per-prompt trace directories"
    )
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument("--sp", action="store_true")
    parser.add_argument("--strength", type=float)
    parser.add_argument("--direction", type=Path, default=Path("direction.bin"))
    parser.add_argument("--image", type=Path, help="normalized image features, little-endian BF16")
    parser.add_argument("--video", type=Path, help="normalized video features, little-endian BF16")
    parser.add_argument(
        "--replay", type=Path, help="parent of merged traces, supplying each decoder's input"
    )
    parser.add_argument("--layer", type=int, help="replay this zero-based layer only")
    parser.add_argument(
        "--tail", type=int, default=0, help="keep only the last N final norm/logit rows per prompt"
    )
    args = parser.parse_args()
    if args.tail < 0:
        parser.error("--tail must be nonnegative")
    if args.strength is not None and (not args.sp or not 0 <= args.strength <= 2):
        parser.error("--strength requires --sp and a value in [0, 2]")
    if args.strength is None:
        args.strength = 1.0
    if args.layer is not None and (not args.replay or args.image or args.video):
        parser.error("--layer requires --replay and takes its inputs directly from the recorded trace")
    run(args)


if __name__ == "__main__":
    main()
