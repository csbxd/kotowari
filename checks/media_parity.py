"""Compare Rust image grids and every BF16 byte to the official CPU processor.

After cargo build --release, run in the checks/requirements-native.txt environment.

    python -m checks.media_parity [--binary target/release/kotowari] [--model MODEL_DIR] [--extended]

The pinned processor defaults match this checkpoint. --model reads its local
configuration explicitly. Neither option loads weights or fetches images.
"""

import argparse
import json
import struct
import subprocess
import tempfile
import zlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import MuseGlimmerImageProcessor


def pattern(width, height, mode="RGB"):
    x = np.arange(width, dtype=np.uint32)[None, :]
    y = np.arange(height, dtype=np.uint32)[:, None]
    if mode == "I;16":
        return Image.fromarray((x * 914 + y * 110).astype(np.uint16))
    ramp = np.stack([x * 31 + y * 13, x * 7 + y * 57, (x ^ y) * 101], axis=2)
    image = Image.fromarray(ramp.astype(np.uint8)).convert(mode)
    if mode in ("RGBA", "LA"):
        image.putalpha(Image.fromarray((x * 31 + y * 77).astype(np.uint8)))
    return image


def png16(path, channels, color_type, transparent):
    """Build true 16-bit multichannel PNGs, which Pillow cannot write directly."""

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    w, h = 50, 31
    values = np.arange(w * h * channels, dtype=np.uint16).reshape(h, -1)
    data = b"".join(b"\0" + (row * 197).astype(">u2").tobytes() for row in values)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">II5B", w, h, 16, color_type, 0, 0, 0))
        + (chunk(b"tRNS", struct.pack(">H", 197)) if transparent else b"")
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )
    return path


def fixtures(folder, extended):
    def save(name, image, **options):
        path = folder / name
        image.save(path, **options)
        return path

    # Single-axis resizes, aspect ratio ties, the 4096-token boundary and downsampling.
    for w, h in [
        (1, 1), (1, 37), (27, 28), (28, 28), (29, 29), (42, 42), (55, 56), (56, 57),
        (57, 57), (70, 39), (72, 73), (80, 80), (89, 111), (144, 156), (295, 127),
        (504, 168), (507, 173), (501, 165), (777, 423), (512, 512), (1024, 1024),
        (1791, 1791), (1792, 1792), (1793, 1793), (2047, 2049), (2560, 1440),
        (4096, 2160), (5, 1003), (2002, 3),
    ]:
        yield save(f"{w}x{h}.png", pattern(w, h))

    yield save("jpeg.jpg", pattern(177, 119), quality=95)
    yield save("full_chroma.jpg", pattern(177, 119), subsampling=0)
    yield save("progressive.jpg", pattern(177, 119), progressive=True)
    for mode in ("L", "CMYK"):
        yield save(f"{mode}.jpg", pattern(177, 119, mode))
    for mode in ("RGBA", "L", "LA", "I;16", "P", "1"):
        yield save(f"{mode}.png", pattern(199, 99, mode))
    for lossless in (False, True):
        for mode in ("RGB", "RGBA"):
            yield save(f"{mode}-{lossless}.webp", pattern(173, 95, mode), lossless=lossless)
    for ext in ("png", "jpg", "webp"):
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[274] = orientation
            yield save(f"exif{orientation}.{ext}", pattern(79, 149), exif=exif)
        if ext != "png":
            exif = Image.Exif()
            exif[274] = 6
            options = {"optimize": True, "quality": 87} if ext == "jpg" else {}
            yield save(f"tiny.{ext}", pattern(7, 5), exif=exif, **options)
    for channels, kind in [(1, 0), (2, 4), (3, 2), (4, 6)]:
        yield png16(folder / f"depth16-{kind}.png", channels, kind, False)
    yield png16(folder / "depth16-trns.png", 1, 0, True)
    # Move Pillow's eXIf chunk just before IEND, after all IDAT chunks.
    data = (folder / "exif6.png").read_bytes()
    start = data.index(b"eXIf") - 4
    end = start + 12 + int.from_bytes(data[start : start + 4], "big")
    late = folder / "exif-after-idat.png"
    late.write_bytes(data[:start] + data[end:-12] + data[start:end] + data[-12:])
    yield late
    with Image.open(folder / "RGBA-False.webp") as frame:
        for ext in ("png", "webp"):
            yield save(f"animated.{ext}", frame, save_all=True, append_images=[ImageOps.flip(frame)])

    if not extended:
        return
    # Keep the larger, seeded matrix optional for machines with limited RAM.
    rng = np.random.default_rng(393)
    for k in range(200):
        w, h = map(int, rng.integers(1, 550, 2))
        if k % 10 == 0:
            w, h = 1 + k // 10, 1 + 2 * k
        if k in (189, 199):
            w, h = (1804, 2433) if k == 189 else (2502, 1407)
        mode = ("RGB", "RGBA", "L", "CMYK", "P")[k % 5]
        ext = ("jpg", "png", "webp")[k % 3]
        if mode == "CMYK" or (mode == "L" and ext == "webp"):
            ext = "jpg"
        if mode in ("RGBA", "P") and ext == "jpg":
            ext = "webp"
        pixels = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        image = Image.fromarray(pixels).convert(mode)
        if mode == "RGBA":
            image.putalpha(Image.fromarray(rng.integers(0, 256, (h, w), dtype=np.uint8)))
        if mode == "P":
            image.info["transparency"] = k
        exif = Image.Exif()
        exif[274] = k % 8 + 1
        yield save(f"random{k}.{ext}", image, quality=int(rng.integers(25, 96)), exif=exif)

    for w, h in [(1, 114688), (114688, 1), (28, 114688), (114688, 28)]:
        yield save(f"{w}x{h}.png", pattern(w, h))
    yield save("pixel-limit.png", Image.new("L", (10000, 4000), 137))


def compare(binary, processor, image, output):
    with Image.open(image) as src:
        batch = processor(images=ImageOps.exif_transpose(src), return_tensors="pt")
    [[t, h, w]] = batch.image_grid_thw.tolist()
    if t != 1 or batch.pixel_values.dtype != torch.float32 or batch.pixel_values.shape != (h * w, 1176):
        raise ValueError(f"{image.name}: unexpected processor output")
    expected = batch.pixel_values.bfloat16().contiguous().view(torch.uint16).numpy()
    output.unlink(missing_ok=True)
    command = [binary, "image", "--input", image, "--output", output]
    actual = json.loads(subprocess.check_output(command))
    grid = {"h": h, "w": w, "tokens": h * w // 4}
    if any(actual.get(k) != v for k, v in grid.items()):
        raise ValueError(f"{image.name}: reference grid {grid}, actual {actual}")
    if output.stat().st_size != expected.nbytes:
        raise ValueError(f"{image.name}: expected {expected.nbytes} bytes, got {output.stat().st_size}")
    bits = np.fromfile(output, dtype="<u2").reshape(expected.shape)
    different = bits != expected
    if different.any():
        i, j = np.unravel_index(different.argmax(), different.shape)
        raise ValueError(
            f"{image.name}: {different.sum()} differing BF16 elements, first at patch {i}, "
            f"element {j}, expected {expected[i, j]:04x}, got {bits[i, j]:04x}"
        )
    return expected.nbytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/kotowari"))
    parser.add_argument("--model", type=Path, help="local processor configuration directory")
    parser.add_argument("--extended", action="store_true", help="include random and 40 MP boundary cases")
    args = parser.parse_args()
    versions = {k: version(k) for k in ("transformers", "torch", "torchvision", "pillow")}
    if versions["transformers"] != "5.19.0":
        raise ValueError("use checks/requirements-native.txt for the reference environment")
    torch.set_num_threads(1)
    processor = (
        MuseGlimmerImageProcessor.from_pretrained(args.model, local_files_only=True)
        if args.model
        else MuseGlimmerImageProcessor()
    )
    count = size = 0
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        folder = Path(tmp)
        for path in fixtures(folder, args.extended):
            size += compare(args.binary, processor, path, folder / "patches.bf16")
            count += 1
    print(json.dumps({"exact": True, "images": count, "bytes": size, "versions": versions}))


if __name__ == "__main__":
    main()
