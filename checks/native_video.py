"""Capture Coder393's native Transformers video path with synthetic RGB frames.

python -m checks.native_video --preprocess-only --binary target/release/kotowari --out validation/pre
python -m checks.native_video --device cuda:0 --out validation/native --case bias72 --case wide
python -m checks.native_text --device cuda:0 --out validation/text --tail 1 \
    --video validation/native/bias72/normalized.bf16 validation/native/bias72/prompt.bin

Each case is a single video. The per-group files are slices of one packed forward.
No video codec, network access, substitute weights or custom spatial pooling.
"""

import argparse
import base64
import io
import json
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor
from transformers.image_utils import load_image

from checks.model_ids import BASE
from checks.native_vision import SOURCE_HASHES, VERSIONS, Trace, digest, load_model, write_json
from checks.paths import MODEL

DATE = "2026-01-01"
SUMS = "e78663de494014c0e985e81746fa8dbb6fe43227af3e3a91bda5abd53d1372dd"
SOURCES = {
    "models/muse_glimmer/modeling_muse_glimmer.py": SOURCE_HASHES["modeling_muse_glimmer"],
    "models/muse_glimmer/processing_muse_glimmer.py": "b6d20c34d7cbd1d4ebdaef7b179cc6153edf0bc735d34b4b5c34e7608cb4f919",
    "models/muse_glimmer/video_processing_muse_glimmer.py": "a75ccc2e4fc2a5f8fefc28d33dbce94345c27caf3af1e8e675580aab0649c5c8",
    "processing_utils.py": "a6289fc280765c492fc9cc4fbbe84a062e596a062f9b2bce6bf43eae680d6010",
    "video_processing_utils.py": "7d51b751f7813250f277e29dc4cb3659d9e44f1068c754a7795ec62246f8b82a",
    "video_utils.py": "b45526df20f3cf6cc9080a67136b52984a69b9d3280e2d14f1a0013137662fa4",
    "vision_utils.py": "bcecd5a92b3266b9926272a549d2b1a0f1fe7646c698c0fa19bd96f976085356",
}

# Source frame count, height, width, source FPS. Never override the processor's target FPS.
CASES = {
    "single": (1, 28, 28, 2.0),  # temporal padding
    "pair": (2, 56, 84, 2.0),
    "bias72": (4, 84, 84, 2.0),  # FC2 bias rounding differs between 36 and 72 rows
    "odd": (5, 112, 168, 2.0),
    "sampled": (9, 57, 89, 3.0),  # both sampling and spatial resizing
    "rounding": (12, 28, 28, 2.4),  # FP32 timestamp at frame 9
    "default_fps": (49, 28, 28, None),
    "wide": (6, 56, 476, 2.0),  # second spatial window
    "tall": (4, 476, 56, 2.0),
    "budget": (4, 513, 513, 2.0),  # 256 tokens per group after resize
}


def provenance(root, preprocess_only):
    pins = {**VERSIONS, "numpy": "2.6.0", "jinja2": "3.1.6", "tokenizers": "0.23.3"}
    versions = {name: version(name) for name in pins}
    if sys.byteorder != "little" or any(versions[k].split("+")[0] != v for k, v in pins.items()):
        raise ValueError(f"expected checks/requirements-native.txt on a little-endian host: {versions}")
    for filename, expected in SOURCES.items():
        if digest(Path(transformers.__file__).parent / filename) != expected:
            raise ValueError(f"unexpected Transformers implementation: {filename}")

    sums = root / "SHA256SUMS"
    if digest(sums) != SUMS:
        raise ValueError("expected the Coder393 BF16 release manifest")
    release = {filename: sha for sha, filename in (line.split() for line in sums.read_text().splitlines())}
    hashes = {"SHA256SUMS": SUMS}

    def verify(filename):
        sha = digest(root / filename)
        if sha != release[filename]:
            raise ValueError(f"unexpected Coder393 file: {filename}")
        hashes[filename] = sha

    for filename in (
        "config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        verify(filename)
    if not preprocess_only:
        index = "model.safetensors.index.json"
        verify(index)
        files = json.loads((root / index).read_bytes())["weight_map"]
        for filename in sorted({f for k, f in files.items() if k.startswith("model.vision_")}):
            verify(filename)
    return {"versions": versions, "implementation_sha256": SOURCES, "checkpoint_sha256": hashes}


def request(frames, height, width, fps):
    # Nonconstant RGB channels and a moving edge expose channel, row and temporal swaps.
    y, x = np.indices((height, width), dtype=np.int32)
    urls = []
    for i in range(frames):
        rgb = np.stack(
            (x * 17 + y * 7 + i * 61, (x ^ y) * 13 + i * 47, y * 11 + i * 29 + 123 * (x < (7 * i) % width)),
            axis=-1,
        ).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        urls.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    video = {"type": "video", "video": urls}
    if fps is not None:
        video["fps"] = fps
    parts = [video, {"type": "text", "text": "Describe the changes in order."}]
    return {
        "model": BASE,
        "reasoning_effort": "low",
        "max_tokens": 64,
        "temperature": 0,
        "messages": [{"role": "user", "content": parts}],
    }


def process(processor, body):
    # The HF list-of-URLs path disallows sampling. Decode the very same PNGs into
    # one THWC tensor so native sample_frames owns both selection and timestamps.
    messages = deepcopy(body["messages"])
    video = messages[0]["content"][0]
    frames = np.stack([np.asarray(load_image(url)) for url in video["video"]])
    video["video"] = torch.from_numpy(frames)
    metadata = {"total_num_frames": len(frames), "fps": video.get("fps")}
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        current_date=DATE,
        reasoning_effort=body["reasoning_effort"],
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"video_metadata": [metadata], "return_metadata": True},
    )


def describe(processor, batch):
    [[t, h, w]] = batch.video_grid_thw.tolist()
    [ids] = batch.input_ids.tolist()
    [metadata] = batch.video_metadata
    indices = metadata.frames_indices.tolist()
    timestamps = metadata.timestamps[::2]
    count = h * w // 4
    if len(timestamps) != t or min(t, h, w) <= 0 or h % 2 or w % 2 or count > 256:
        raise ValueError("invalid video grid or sampled timestamps")
    if (
        ids.count(200082) != 1
        or ids.count(200083) != 1
        or ids.count(200087) != t - 1
        or ids.count(200091) != t * count
    ):
        raise ValueError("video delimiters or placeholder count mismatch")
    pos = ids.index(200082) + 1
    groups = []
    for i, ts in enumerate(timestamps):
        start = ids.index(200091, pos)
        timestamp_ids = ids[pos:start]
        timestamp = processor.tokenizer.decode(timestamp_ids, skip_special_tokens=False)
        if timestamp != f"Time: {ts:.1f}s":
            raise ValueError(f"unexpected group {i} timestamp: {timestamp!r}")
        end = start + count
        if ids[start:end] != [200091] * count or ids[end] != (200087 if i + 1 < t else 200083):
            raise ValueError(f"unexpected group {i} video span")
        groups.append(
            {
                "start": start,
                "count": count,
                "timestamp": timestamp,
                "timestamp_ids": timestamp_ids,
                "frame_indices": indices[2 * i : 2 * i + 2],
                "image_grid_thw": [[1, h, w]],
                "patch_offset": i * h * w,
                "feature_offset": i * count,
            }
        )
        pos = end + 1
    return {
        "input_ids": ids,
        "video_grid_thw": [[t, h, w]],
        "video_tokens": t * count,
        "source_fps": metadata.fps,
        "frames_indices": indices,
        "groups": groups,
    }


def capture_tensors(folder, batch, model, device):
    [[t, h, w]] = batch.video_grid_thw.tolist()
    rows = t * h * w
    pixels = batch.pixel_values_videos
    if pixels.dtype != torch.float32 or list(pixels.shape) != [rows, 1176]:
        raise ValueError("expected native FP32 video patches")
    shapes = {"patches.bf16": [rows, 1176]}
    if model is not None:
        shapes["normalized.bf16"] = shapes["features.f32"] = [rows // 4, 6656]
    write = Trace(folder, shapes)
    if model is None:
        write("patches", pixels.bfloat16())
    else:
        linear = model.vision_tower.patch_embedder.patch_embedding
        # Observe the operand after the model's own FP32 -> BF16 cast. Keep
        # all temporal groups packed for every biased GEMM and the final RMS.
        with linear.register_forward_pre_hook(lambda _, args: write("patches", args[0])):
            result = model.get_video_features(
                pixel_values_videos=pixels.to(device), video_grid_thw=batch.video_grid_thw.to(device)
            )
        (normalized,) = result.pooler_output
        write("normalized", normalized)
        write("features", normalized.float())
    if write.pending:
        raise ValueError(f"missing native tensors: {list(write.pending)}")
    return shapes


def split_groups(folder, manifest):
    groups = manifest["groups"]
    for i, group in enumerate(groups):
        target = folder / f"group.{i}"
        target.mkdir()
        group["sha256_tensors"] = {}
        for name, (rows, cols) in manifest["shapes"].items():
            size = rows // len(groups) * cols * (4 if name.endswith(".f32") else 2)
            with (folder / name).open("rb") as source:
                source.seek(i * size)
                data = source.read(size)
            if len(data) != size:
                raise ValueError(f"truncated packed tensor: {name}")
            (target / name).write_bytes(data)
            group["sha256_tensors"][name] = digest(target / name)


def check_render(binary, root, folder, manifest):
    media_dir = folder / "rust"
    output = subprocess.check_output(
        [binary.resolve(), "render", "--model", root, "--date", DATE, "--media-dir", media_dir],
        input=(folder / "request.json").read_bytes(),
    )
    actual = json.loads(output)
    (media_dir / "render.json").write_bytes(output)
    for i, (ref, got) in enumerate(zip_longest(manifest["input_ids"], actual["ids"])):
        if ref != got:
            raise ValueError(f"{folder.name} token {i}: Transformers {ref}, Rust {got}")
    [[t, h, w]] = manifest["video_grid_thw"]
    if len(actual["media"]) != t:
        raise ValueError(f"{folder.name}: expected {t} video groups, got {len(actual['media'])}")
    for i, (group, item) in enumerate(zip(manifest["groups"], actual["media"], strict=True)):
        expected = {
            "patches": f"0.{i}.bf16",
            "video": True,
            "h": h,
            "w": w,
            "start": group["start"],
            "count": group["count"],
        }
        if item != expected or item["video"] is not True:
            raise ValueError(f"{folder.name} group {i}: expected {expected}, got {item}")
        path = media_dir / item["patches"]
        if path.stat().st_size != h * w * 1176 * 2:
            raise ValueError(f"invalid patch byte count in {path}")
        ref = np.fromfile(folder / f"group.{i}" / "patches.bf16", dtype="<u2")
        got = np.fromfile(path, dtype="<u2")
        different = np.flatnonzero(ref != got)
        if len(different):
            j = int(different[0])
            raise ValueError(
                f"{path}: {len(different)} BF16 differences, first at {divmod(j, 1176)}: "
                f"Transformers {ref[j]:#06x}, Rust {got[j]:#06x}"
            )


@torch.inference_mode()
def run(args):
    info = provenance(args.model, args.preprocess_only)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    device = torch.device("cpu" if args.preprocess_only else args.device)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = None if args.preprocess_only else load_model(args.model, device)
    blas = None
    for case in args.case or CASES:
        folder = args.out / case
        folder.mkdir(parents=True, exist_ok=False)
        body = request(*CASES[case])
        (folder / "request.json").write_text(json.dumps(body, allow_nan=False) + "\n")
        batch = process(processor, body)
        manifest = describe(processor, batch)
        np.asarray(manifest["input_ids"], dtype="<i4").tofile(folder / "prompt.bin")
        shapes = capture_tensors(folder, batch, model, device)
        if device.type == "cuda" and blas is None:
            from checks.native_vision_blas import libraries, require_native_blas

            blas = libraries()
            require_native_blas(blas)
        manifest.update(
            **info,
            date=DATE,
            device=str(device),
            preprocess_only=args.preprocess_only,
            attention=None if args.preprocess_only else "eager",
            blas=blas,
            sha256_prompt=digest(folder / "prompt.bin"),
            sha256_request=digest(folder / "request.json"),
            shapes=shapes,
            sha256_tensors={name: digest(folder / name) for name in shapes},
        )
        split_groups(folder, manifest)
        write_json(folder / "manifest.json", manifest)
        if args.binary:
            check_render(args.binary, args.model, folder, manifest)
        print(
            json.dumps(
                {
                    "case": case,
                    "video_grid_thw": manifest["video_grid_thw"],
                    "frames_indices": manifest["frames_indices"],
                    "video_tokens": manifest["video_tokens"],
                    "render_checked": bool(args.binary),
                    "preprocess_only": args.preprocess_only,
                }
            ),
            flush=True,
        )


def compare_worker(args):
    """Compare the normalized features actually returned by the worker for each group."""
    jobs, rows = bytearray(), []
    for case in args.case or CASES:
        folder = args.out / case
        groups = json.loads((folder / "rust" / "render.json").read_bytes())["media"]
        packed = sum(g["h"] * g["w"] for g in groups)
        jobs.extend(b"begin 0 0 0 1 0 0 0 0 393 0\n")
        for i, group in enumerate(groups):
            jobs.extend("vision {start} {h} {w} ".format(**group).encode() + f"{packed}\n".encode())
            jobs.extend((folder / "rust" / group["patches"]).read_bytes())
            jobs.extend(b"features\n")
            rows.append((folder, i, group["count"]))
    result = subprocess.run(
        [args.worker, "4096", "4096", "0", "1", "1", "rpc"],
        input=jobs,
        stdout=subprocess.PIPE,
        check=True,
    )
    stream = io.BytesIO(result.stdout)
    if stream.readline() != b"ready\n":
        raise ValueError("expected a ready worker")
    summary = []
    features = {}
    for folder, i, count in rows:
        ack = b"ok\n" if i else b"ok\nok\n"
        if stream.read(len(ack)) != ack:
            raise ValueError("incorrect vision RPC acknowledgement")
        raw = stream.read(count * 6656 * 4)
        if stream.readline() != b"ok\n" or len(raw) != count * 6656 * 4:
            raise ValueError("invalid vision feature response")
        path = folder / f"group.{i}"
        (path / "worker.f32").write_bytes(raw)
        ref = np.fromfile(path / "features.f32", dtype="<u4")
        got = np.frombuffer(raw, dtype="<u4")
        if ref.shape != got.shape or not all(np.isfinite(a.view("<f4")).all() for a in (ref, got)):
            raise ValueError("invalid or non-finite video features")
        if np.any(got & 65535):
            raise ValueError("video RPC must exactly widen BF16")
        features.setdefault(folder, bytearray()).extend((got >> 16).astype("<u2").tobytes())
        summary.append(
            dict(
                case=folder.name,
                group=i,
                elements=int(got.size),
                different=int(np.count_nonzero(got != ref)),
                sha256=digest(path / "worker.f32"),
            )
        )
    if stream.read(1):
        raise ValueError("unexpected trailing worker output")
    for folder, data in features.items():
        (folder / "worker.bf16").write_bytes(data)
    report = dict(
        groups=summary,
        elements=sum(r["elements"] for r in summary),
        different=sum(r["different"] for r in summary),
        worker_sha256=digest(args.worker),
    )
    write_json(args.out / "worker.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}))
    if not summary or report["different"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument(
        "--binary", type=Path, help="compare Rust token IDs, group spans and all BF16 patches"
    )
    parser.add_argument(
        "--case", action="append", choices=CASES, help="repeat to select cases, default all"
    )
    parser.add_argument("--worker", type=Path, help="compare CUDA features from Rust patches, both GPUs")
    args = parser.parse_args()
    if args.worker and (args.preprocess_only or not args.binary):
        parser.error("--worker requires --binary and a full video forward")
    run(args)
    if args.worker:
        torch.cuda.empty_cache()
        compare_worker(args)


if __name__ == "__main__":
    main()
