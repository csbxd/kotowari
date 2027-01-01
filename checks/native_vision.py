"""Capture the pinned MuseGlimmer image path and compare the trace-build worker."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from checks.paths import MODEL

# Coder393 BF16 SHA256SUMS. The pinned vision config fixes the 16 heads.
CHECKPOINT_HASHES = {
    "config.json": "7e438b19163a4b1a620e2f54e87512bb799abd24f662555d1047ce395746cf3e",
    "processor_config.json": "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8",
    "model.safetensors.index.json": "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780",
}
SOURCE_HASHES = {
    "modeling_muse_glimmer": "2dd688c837bb0ec1f2dd968edaf440953d15b3121e58b1b097c6d78bbdc65399",
    "image_processing_muse_glimmer": "827b93a32e8a4b3c80c35395cc261f798a3af3b17665116b0b30d40906a960a9",
}
VERSIONS = {"transformers": "5.19.0", "torch": "2.16.0", "torchvision": "0.29.2", "pillow": "13.0.0"}
ATTENTION_REPLAY = "q256_native_softmax_and_full_pv"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def layout(h, w, *, preprocess_only=False):
    """The public checkpoint's one-image trace. Never trust a partial manifest."""
    n = h * w
    if min(h, w) <= 0 or h % 2 or w % 2 or n > 16384:
        raise ValueError(f"invalid image grid {(1, h, w)}")
    shapes = {"patches.bf16": [n, 1176]}
    if preprocess_only:
        return shapes
    shapes["order.i32"] = [n]
    shapes["windows.i32"] = [math.ceil(h / 32) * math.ceil(w / 32) + 1]
    for name in ("patch_embedding", "embeddings", "ln_pre"):
        shapes[name + ".bf16"] = [n, 1536]
    for i in range(50):
        for stage in ("norm1", "q", "k", "v", "attention", "attn_residual", "norm2", "gelu", "output"):
            shapes[f"layer.{i}.{stage}.bf16"] = [n, 8960 if stage == "gelu" else 1536]
    shapes["ln_post.bf16"] = [n, 1536]
    shapes["shuffle.bf16"] = [n // 4, 6144]
    for name in ("adapter.0", "adapter.1"):
        shapes[name + ".bf16"] = [n // 4, 4096]
    shapes["projection.bf16"] = [n // 4, 6656]
    shapes["normalized.bf16"] = [n // 4, 6656]
    shapes["features.f32"] = [n // 4, 6656]
    return shapes


def load_model(root, device):
    """Instantiate the official graph on meta and materialize only its vision branch."""
    import torch
    from safetensors import safe_open
    from transformers import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerModel,
        MuseGlimmerVisionRotaryEmbedding,
    )

    config = MuseGlimmerConfig.from_pretrained(root, local_files_only=True)
    if config.dtype != torch.bfloat16:
        raise ValueError("BF16 checkpoint required")
    with torch.device("meta"):
        model = MuseGlimmerModel._from_config(config, dtype=torch.bfloat16, attn_implementation="eager")
    # Non-persistent buffers have no safetensors entries. Let the original CPU
    # constructor compute inv_freq in FP32, then move it without a dtype cast.
    model.vision_tower.rotary_emb = MuseGlimmerVisionRotaryEmbedding(config.vision_config).to(device)
    if model.vision_tower.rotary_emb.inv_freq.dtype != torch.float32:
        raise ValueError("unexpected vision RoPE dtype")
    if model.vision_tower.config._attn_implementation != "eager":
        raise ValueError("expected eager vision attention")
    files = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    expected = {k for k in files if k.startswith("model.vision_")}
    with ExitStack() as stack:
        shards = {}
        for branch in ("vision_tower", "vision_adapter", "vision_projection"):
            module = getattr(model, branch)
            state = {}
            for key in module.state_dict():
                name = f"model.{branch}.{key}"
                expected.remove(name)
                filename = files[name]
                if filename not in shards:
                    shards[filename] = stack.enter_context(safe_open(root / filename, framework="pt"))
                tensor = shards[filename].get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"non-BF16 weight {name}")
                state[key] = tensor.to(device)
            module.load_state_dict(state, strict=True, assign=True)
    if expected:
        raise ValueError(f"unused vision weights {sorted(expected)}")
    return model.eval()


def trace_forward(model, pixels, grid, write, head_batch=None):
    """Observe native inputs/outputs, optionally evaluating independent heads in batches."""
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

    tower = model.vision_tower
    original_window = muse.get_vision_window_index
    original_rotate = muse.apply_rotary_pos_emb_vision
    layers = iter(range(len(tower.layers)))

    def window(*args, **kwargs):
        order, offsets = original_window(*args, **kwargs)
        write("order", order.int())
        write("windows", offsets)
        return order, offsets

    def rotate(*args, **kwargs):
        q, k = original_rotate(*args, **kwargs)
        i = next(layers)
        write(f"layer.{i}.q", q.view(q.shape[1], -1))
        write(f"layer.{i}.k", k.view(k.shape[1], -1))
        return q, k

    with ExitStack() as stack:
        if head_batch:
            # At 16,384 patches all 16 heads would materialize 8 GiB of
            # BF16 scores plus a 16 GiB FP32 softmax and its conversions.
            # Partition only the independent head axis of global layers.
            # Local windows use the unmodified eager call, including all heads.
            eager = muse.eager_attention_forward
            full = {
                layer.attn
                for i, layer in enumerate(tower.layers)
                if tower.config.layer_types[i] == "full_attention"
            }

            def per_head(module, query, key, value, **opts):
                if module not in full:
                    return eager(module, query, key, value, **opts)
                if module.num_key_value_groups != 1 or opts.get("dropout", 0) != 0:
                    raise ValueError("head batching requires independent vision heads at inference")
                tiles = [t.split(head_batch, dim=1) for t in (query, key, value)]
                chunks = [eager(module, *qkv, **opts)[0] for qkv in zip(*tiles, strict=True)]
                return torch.cat(chunks, dim=2), None

            stack.enter_context(patch.object(muse, "eager_attention_forward", per_head))
        stack.enter_context(patch.object(muse, "get_vision_window_index", window))
        stack.enter_context(patch.object(muse, "apply_rotary_pos_emb_vision", rotate))

        def tap(module, name, before=False):
            if before:
                handle = module.register_forward_pre_hook(lambda _, args: write(name, args[0]))
            else:
                handle = module.register_forward_hook(lambda _, args, y: write(name, y))
            stack.callback(handle.remove)

        tap(tower.patch_embedder.patch_embedding, "patches", before=True)
        tap(tower.patch_embedder.patch_embedding, "patch_embedding")
        tap(tower.patch_embedder, "embeddings")
        tap(tower.ln_pre, "ln_pre")
        for i, layer in enumerate(tower.layers):
            name = f"layer.{i}."
            tap(layer.norm1, name + "norm1")
            tap(layer.attn.v_proj, name + "v")
            tap(layer.attn.proj, name + "attention", before=True)
            tap(layer.norm2, name + "attn_residual", before=True)
            tap(layer.norm2, name + "norm2")
            tap(layer.mlp.fc2, name + "gelu", before=True)
            tap(layer, name + "output")
        tap(tower.ln_post, "ln_post")
        tap(model.vision_adapter.fc1, "shuffle", before=True)
        tap(model.vision_adapter.fc2, "adapter.0", before=True)
        tap(model.vision_adapter, "adapter.1")
        tap(model.vision_projection, "projection")
        result = model.get_image_features(pixel_values=pixels, image_grid_thw=grid)
        (normalized,) = result.pooler_output
        write("normalized", normalized)
        # features RPC transports the BF16 result in a float32 buffer.
        write("features", normalized.float())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def reproduced_reduction(name, check):
    # Older diagnostics included a manual FP32 bias epilogue. A different
    # rounding point cannot establish equivalence, even if it matches a trace.
    methods = {
        "embeddings.bf16": "sequential_position_sum",
        "normalized.bf16": "perception_rms_packed",
    }
    method = methods.get(name)
    if name.startswith("layer.") and name.endswith(".attention.bf16"):
        # Archived controls could use tiled PV or a different softmax tree.
        method = ATTENTION_REPLAY
    return (
        method is not None
        and check.get("method") == method
        and check.get("exact") is True
        and type(check.get("different")) is int
        and check.get("different") == 0
    )


class Trace:
    """Write the native result before optionally installing the exact next operand."""

    def __init__(self, output, shapes, replay=None):
        self.output = output
        self.pending = shapes.copy()
        self.replay = replay
        self.digests = {} if replay else None
        self.differences = []

    def __call__(self, stage, value):
        import torch

        ext = {torch.int32: ".i32", torch.bfloat16: ".bf16", torch.float32: ".f32"}[value.dtype]
        name = stage + ext
        if list(value.shape) != self.pending.pop(name):
            raise ValueError(f"unexpected shape {name} {tuple(value.shape)}")
        data = value.detach().contiguous().cpu()
        if ext != ".i32" and not data.isfinite().all().item():
            raise ValueError(f"nonfinite reference {name}")
        if ext == ".bf16":
            data = data.view(torch.uint16)
        data.numpy().tofile(self.output / name)
        if self.replay is None:
            return
        actual = (self.replay / name).read_bytes()
        self.digests[name] = hashlib.sha256(actual).hexdigest()
        if len(actual) != data.nbytes:
            raise ValueError(f"wrong replay tensor length {name}")
        if actual != data.numpy().tobytes():
            self.differences.append(name)
            if ext == ".i32":
                raise ValueError(f"cannot replay a different window layout at {name}")
        if ext == ".bf16":
            bits = np.frombuffer(actual, "<u2")
            if np.any((bits & 0x7F80) == 0x7F80):
                raise ValueError(f"nonfinite replay input {name}")
            # Preserve aliases. In particular, norm2's input is also the
            # residual used after the MLP, and the q/k taps are 2D views.
            value.copy_(torch.from_numpy(bits.copy()).view(torch.bfloat16).view_as(value))


@contextmanager
def managed_workspace(output):
    """Use host-backed CUDA storage without changing the eager attention graph."""
    import ctypes

    import torch

    path = Path("build/vision_memory.so").resolve(strict=True)
    library = ctypes.CDLL(str(path))
    library.vision_peak.restype = ctypes.c_uint64
    library.vision_allocations.restype = ctypes.c_uint64
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(path), "vision_malloc", "vision_free")
    torch.cuda.empty_cache()
    pool = torch.cuda.MemPool(allocator.allocator())
    with torch.cuda.use_mem_pool(pool):
        yield
        torch.cuda.synchronize()
    write_json(
        output / "memory.json",
        {
            "library_sha256": digest(path),
            "managed_allocations": library.vision_allocations(),
            "managed_peak_bytes": library.vision_peak(),
        },
    )


def capture(args):
    import torch
    from PIL import Image
    from transformers import MuseGlimmerImageProcessor
    from transformers.image_utils import load_image
    from transformers.models.muse_glimmer import image_processing_muse_glimmer, modeling_muse_glimmer

    versions = {name: version(name) for name in VERSIONS}
    if sys.byteorder != "little" or any(
        versions[name].split("+")[0] != pin for name, pin in VERSIONS.items()
    ):
        raise ValueError(
            f"requires checks/requirements-native.txt and a little-endian host, found {versions}"
        )
    for module in (image_processing_muse_glimmer, modeling_muse_glimmer):
        if digest(Path(module.__file__)) != SOURCE_HASHES[module.__name__.split(".")[-1]]:
            raise ValueError(f"unexpected implementation {module.__file__}")
    hashes = {name: digest(args.model / name) for name in ("processor_config.json", "config.json")}
    if not args.preprocess_only:
        hashes["model.safetensors.index.json"] = digest(args.model / "model.safetensors.index.json")
    processor = MuseGlimmerImageProcessor.from_pretrained(args.model, local_files_only=True)
    torch.set_float32_matmul_precision("highest")
    if not args.preprocess_only and torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = blas = None
    with torch.inference_mode():
        for path in args.images:
            with Image.open(path) as image:
                batch = processor(images=load_image(image), return_tensors="pt")
            grid = batch.image_grid_thw
            [[t, h, w]] = grid.tolist()
            if t != 1 or batch.pixel_values.dtype != torch.float32:
                raise ValueError("expected one CPU-processed still image with FP32 pixels")
            shapes = layout(h, w, preprocess_only=args.preprocess_only)
            output = args.out / path.stem
            output.mkdir(parents=True, exist_ok=False)
            write = Trace(output, shapes, args.replay)
            reductions = {}
            if args.preprocess_only:
                write("patches", batch.pixel_values.bfloat16())
            else:
                if model is None:
                    model = load_model(args.model, args.device)
                with managed_workspace(output) if getattr(args, "managed", False) else nullcontext():
                    trace_forward(
                        model,
                        batch.pixel_values.to(args.device),
                        grid.to(args.device),
                        write,
                        getattr(args, "head_batch", None),
                    )
                    if args.replay and write.differences and not write.pending:
                        from .native_vision_reduction import witnesses

                        reductions = witnesses(
                            model, grid.to(args.device), args.replay, shapes, write.differences
                        )
                if torch.device(args.device).type == "cuda":
                    from .native_vision_blas import libraries, require_native_blas

                    if blas is None:
                        blas = libraries()
                        require_native_blas(blas)
                    write_json(output / "blas.json", blas)
            if write.pending:
                raise ValueError(f"missing reference stages {list(write.pending)}")
            manifest = {
                "versions": versions,
                "source_sha256": digest(path),
                "implementation_sha256": SOURCE_HASHES,
                "checkpoint_sha256": hashes,
                "replay_sha256": write.digests,
                "image_grid_thw": grid.tolist(),
                "image_tokens": h * w // 4,
                "preprocess_only": args.preprocess_only,
                "device": "cpu" if args.preprocess_only else str(args.device),
                "attention": None if args.preprocess_only else "eager",
                "shapes": shapes,
            }
            if getattr(args, "head_batch", None):
                manifest["eager_head_batch"] = args.head_batch
                manifest["head_batch_scope"] = "full_attention"
            if args.replay:
                manifest["reduction_checks"] = reductions
            write_json(output / "manifest.json", manifest)
            print(
                json.dumps(
                    {
                        "reference": str(output),
                        "replay": bool(args.replay),
                        "stages": len(shapes),
                        "image_grid_thw": grid.tolist(),
                        "image_tokens": h * w // 4,
                    }
                ),
                flush=True,
            )


def run_worker(worker, dest, h, w, patches):
    """Run a single image in an offline trace build. No service connection."""
    dest.mkdir(parents=True, exist_ok=False)
    data = b"begin 0 0 0 1 0 0 0 0 393 0\n" + f"vision 1 {h} {w}\n".encode() + patches + b"features\n"
    result = subprocess.run(
        [worker, "4096", "4096", "0", "1", "1", "rpc"],
        env=dict(os.environ, KOTOWARI_VISION_TRACE=str(dest.resolve())),
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    )
    prefix, suffix = b"ready\nok\nok\n", b"ok\n"
    rows = result.stdout[len(prefix) : -len(suffix)]
    if (
        not result.stdout.startswith(prefix)
        or not result.stdout.endswith(suffix)
        or len(rows) != h * w * 6656
    ):
        raise ValueError("invalid worker features RPC response")
    (dest / "features.f32").write_bytes(rows)


def compare_field(reference, actual, name, shape):
    dtype = {".i32": "<i4", ".bf16": "<u2", ".f32": "<u4"}[Path(name).suffix]
    size = math.prod(shape) * np.dtype(dtype).itemsize
    arrays = []
    for side, root in (("reference", reference), ("actual", actual)):
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            return {"exact": False, "error": f"{side} missing or incorrect length", "expected_bytes": size}
        arrays.append(np.memmap(path, mode="r", dtype=dtype))
    count = invalid = 0
    worker_hash = hashlib.sha256()
    maximum = 0.0
    detail = {}
    for start in range(0, math.prod(shape), 1 << 20):
        a, b = (x[start : start + (1 << 20)] for x in arrays)
        worker_hash.update(b)
        different = a != b
        count += int(different.sum())
        if dtype == "<i4":
            x, y = a.astype(np.int64), b.astype(np.int64)
        elif dtype == "<u2":
            x, y = ((u.astype("<u4") << 16).view("<f4") for u in (a, b))
        else:
            x, y = a.view("<f4"), b.view("<f4")
        valid = np.isfinite(x) & np.isfinite(y)
        invalid += int((~valid).sum())
        bad = different | ~valid
        if bad.any() and not detail:
            j = int(bad.argmax())
            detail = {
                "first_index": [int(i) for i in np.unravel_index(start + j, shape)],
                "reference_bits": int(a[j]),
                "actual_bits": int(b[j]),
            }
        if different.any() and valid.any():
            delta = np.abs(x[valid].astype(np.float64) - y[valid])
            maximum = max(maximum, float(delta.max()))
    return {
        "actual_sha256": worker_hash.hexdigest(),
        "exact": count == invalid == 0,
        "different": count,
        "nonfinite_pairs": invalid,
        "max_abs_finite": maximum,
        **detail,
    }


def compare(reference, actual, shapes, replay=None):
    fields = {name: compare_field(reference, actual, name, shape) for name, shape in shapes.items()}
    first = next((name for name, item in fields.items() if not item["exact"]), None)
    report = {
        "strict_bit_exact": first is None,
        "first_divergence": first,
        "status": "bit_exact" if first is None else "unresolved",
        "fields": fields,
    }
    if replay:
        local = []
        inherited = []
        for name, shape in shapes.items():
            result = compare_field(replay, actual, name, shape)
            fields[name]["same_operands"] = result
            if not result["exact"]:
                local.append(name)
            elif not fields[name]["exact"]:
                inherited.append(name)
        report["local_divergences"] = local
        report["inherited_count"] = len(inherited)
    return report


def process_image(path, binary):
    executable = binary or Path("target/release/kotowari")
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "patches.bf16"
        info = json.loads(
            subprocess.check_output([executable, "image", "--input", path, "--output", target])
        )
        h, w = info["h"], info["w"]
        if info["tokens"] != h * w // 4:
            raise ValueError("Rust token count inconsistent with image grid")
        return h, w, target.read_bytes()


def collect(args, manifest):
    if args.patches is not None:
        h, w = args.grid
        patches = args.patches.read_bytes()
        source = "external"
    else:
        (path,) = args.images
        if digest(path) != manifest["source_sha256"]:
            raise ValueError("source image differs from reference")
        h, w, patches = process_image(path, args.preprocessor)
        source = "rust"
    if [[1, h, w]] != manifest["image_grid_thw"]:
        return {
            "strict_bit_exact": False,
            "first_divergence": "image_grid_thw",
            "status": "unresolved",
            "fields": {"image_grid_thw": {"exact": False, "actual": [[1, h, w]]}},
        }
    if len(patches) != h * w * 1176 * 2:
        raise ValueError("incorrect patch byte length")
    if manifest["preprocess_only"]:
        args.actual.mkdir(parents=True, exist_ok=False)
        (args.actual / "patches.bf16").write_bytes(patches)
    else:
        run_worker(args.worker, args.actual, h, w, patches)
    write_json(
        args.actual / "input.json",
        {
            "preprocessor": source,
            "image_grid_thw": [[1, h, w]],
            "patches_sha256": hashlib.sha256(patches).hexdigest(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="capture reference in OUT/<image stem>/")
    action.add_argument("--reference", type=Path, help="compare one existing reference case")
    parser.add_argument(
        "--replay", type=Path, help="worker inputs for --out, local HF trace for --reference"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument(
        "--managed",
        action="store_true",
        help="use CUDA managed memory for the largest eager softmax buffers",
    )
    parser.add_argument(
        "--head-batch",
        type=int,
        choices=(1, 2, 4, 8),
        help="bound eager memory by executing independent heads in groups",
    )
    parser.add_argument("--actual", type=Path, help="worker trace directory for one case")
    parser.add_argument("--worker", type=Path, help="capture with a trace binary before comparing")
    parser.add_argument("--preprocessor", type=Path, help="Rust CLI binary for the image subcommand")
    parser.add_argument(
        "--patches", type=Path, help="use external BF16 patch data instead of decoding an image"
    )
    parser.add_argument("--grid", type=int, nargs=2, metavar=("H", "W"))
    parser.add_argument("--report", type=Path, help="write full comparison to this JSON file")
    parser.add_argument("images", type=Path, nargs="*")
    args = parser.parse_args()
    if args.managed and (
        not args.out
        or args.preprocess_only
        or args.head_batch
        or not args.device.startswith("cuda")
        or len(args.images) != 1
    ):
        parser.error("--managed requires one unsplit CUDA --out forward")
    if args.head_batch and (not args.out or args.preprocess_only):
        parser.error("--head-batch requires a full --out forward")
    if args.out:
        if not args.images or any(
            (args.actual, args.worker, args.patches, args.grid, args.report, args.preprocessor)
        ):
            parser.error("--out needs input images and no worker/comparison arguments")
        if args.replay and (len(args.images) != 1 or args.preprocess_only):
            parser.error("--replay needs one full image")
        capture(args)
        return 0
    if not args.actual or args.preprocess_only:
        parser.error("--reference needs --actual and uses the reference manifest to select stages")
    if args.reference.resolve() == args.actual.resolve() or (args.actual / "manifest.json").exists():
        parser.error("--actual must be a separate worker trace")
    if args.preprocessor and len(args.images) != 1:
        parser.error("--preprocessor requires one source image")
    reference_bytes = (args.reference / "manifest.json").read_bytes()
    manifest = json.loads(reference_bytes)
    [[t, h, w]] = manifest["image_grid_thw"]
    shapes = layout(h, w, preprocess_only=manifest["preprocess_only"])
    if (
        t != 1
        or manifest["shapes"] != shapes
        or manifest["versions"]["transformers"] != "5.19.0"
        or manifest.get("implementation_sha256") != SOURCE_HASHES
        or manifest.get("replay_sha256") is not None
    ):
        parser.error("unsupported or incomplete native reference manifest")
    result = None
    if args.worker or args.images or args.patches or args.grid:
        if args.replay:
            parser.error("compare a replay with an existing worker trace")
        if bool(args.worker) == manifest["preprocess_only"]:
            parser.error("capture requires --worker only for a full vision reference")
        if bool(args.patches) != bool(args.grid) or len(args.images) + bool(args.patches) != 1:
            parser.error("supply one source image or --patches FILE --grid H W for capture")
        result = collect(args, manifest)
    inputs = args.actual / "input.json"
    if inputs.is_file():
        worker = json.loads(inputs.read_bytes())
        if (
            worker["image_grid_thw"] != manifest["image_grid_thw"]
            or digest(args.actual / "patches.bf16") != worker["patches_sha256"]
        ):
            parser.error("worker grid or patch input differs from capture")
    if args.replay:
        replay_bytes = (args.replay / "manifest.json").read_bytes()
        replay = json.loads(replay_bytes)
        hashes = replay.pop("replay_sha256")
        reductions = replay.pop("reduction_checks", {})
        if (
            manifest["preprocess_only"]
            or {**replay, "replay_sha256": None} != manifest
            or not isinstance(hashes, dict)
            or hashes.keys() != shapes.keys()
        ):
            parser.error("incompatible replay manifest")
    if result is None:
        result = compare(args.reference, args.actual, shapes, args.replay)
    result["reference_manifest_sha256"] = hashlib.sha256(reference_bytes).hexdigest()
    result["eager_head_batch"] = manifest.get("eager_head_batch")
    result["head_batch_scope"] = manifest.get("head_batch_scope")
    if inputs.is_file():
        result["preprocessor"] = worker["preprocessor"]
    if args.replay:
        result["replay_manifest_sha256"] = hashlib.sha256(replay_bytes).hexdigest()
        for name, row in result["fields"].items():
            for item in (row, row["same_operands"]):
                if "actual_sha256" not in item or item["actual_sha256"] != hashes[name]:
                    parser.error(f"replay input differs from actual {name}")
        local = result["local_divergences"]
        result["reduction_checks"] = reductions
        result["unexplained_local"] = [
            name for name in local if not reproduced_reduction(name, reductions.get(name, {}))
        ]
        if local:
            result["status"] = "unresolved" if result["unexplained_local"] else "reproduced_by_reduction"
    result["image_grid_thw"] = manifest["image_grid_thw"]
    result["preprocess_only"] = manifest["preprocess_only"]
    if args.report:
        write_json(args.report, result)
        fields = result.pop("fields")
        result["report"] = str(args.report)
        result["first_detail"] = fields.get(result["first_divergence"])
        result["normalized"] = fields.get("normalized.bf16")
        result["features"] = fields.get("features.f32")
    print(json.dumps(result, allow_nan=False))
    return int(not result["strict_bit_exact"] or bool(result.get("local_divergences")))


if __name__ == "__main__":
    raise SystemExit(main())
