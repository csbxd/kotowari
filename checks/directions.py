"""Check the Rust SP input against the GGUF directory and an independent FP64 norm."""

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path

from checks.paths import MODEL

NAME = "Muse-Glimmer-1.5-30B-refusal-direction.gguf"
LAYERS, WIDTH = 51, 6656
MAX_HEADER = 1 << 20


def source_path():
    return Path(os.getenv("KOTOWARI_DIRECTION_FILE", MODEL.parent / NAME))


def source_sha256(raw):
    digest = hashlib.sha256(raw).hexdigest()
    pin = os.getenv("KOTOWARI_DIRECTION_SHA256")
    if pin is not None and digest != pin.lower():
        raise ValueError("SP source SHA-256 mismatch")
    return digest


def reference(raw):
    # Resolve named rows independently of the Rust parser and their on-disk order.
    cursor = 0

    def take(size):
        nonlocal cursor
        start = cursor
        cursor += size
        if cursor > min(len(raw), MAX_HEADER):
            raise ValueError("Truncated or oversized GGUF header")
        return raw[start:cursor]

    def unpack(fmt):
        return struct.unpack(fmt, take(struct.calcsize(fmt)))

    def string():
        return take(unpack("<Q")[0]).decode("utf-8")

    magic, version, layers, count = unpack("<4sIQQ")
    if (magic, version, layers) != (b"GGUF", 3, LAYERS):
        raise ValueError("Wrong GGUF version or tensor count")
    fields = {}
    # GGUF scalar type codes. Strings have a length prefix, arrays are unsupported.
    types = ("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")
    for _ in range(count):
        key = string()
        (kind,) = unpack("<I")
        if key in fields or kind >= len(types) or kind == 9:
            raise ValueError("Duplicate or unsupported GGUF field")
        fields[key] = (kind, string() if kind == 8 else unpack("<" + types[kind])[0])
    if (
        fields.get("general.architecture") != (8, "controlvector")
        or fields.get("controlvector.model_hint") != (8, "muse-glimmer")
        or fields.get("controlvector.layer_count") != (4, LAYERS)
    ):
        raise ValueError("Incompatible SP metadata")
    kind, alignment = fields.get("general.alignment", (4, 32))
    if kind != 4 or not 4 <= alignment <= 4096 or alignment & (alignment - 1):
        raise ValueError("Invalid GGUF alignment")

    def aligned(size):
        return (size + alignment - 1) // alignment * alignment

    names = [f"direction.{i}" for i in range(1, LAYERS + 1)]
    offsets = {}
    for _ in names:
        name = string()
        dims, width, kind, offset = unpack("<IQIQ")
        if (dims, width, kind) != (1, WIDTH, 0) or name not in names or name in offsets:
            raise ValueError("Invalid or duplicate SP vector")
        offsets[name] = offset
    start, stride = aligned(cursor), aligned(WIDTH * 4)
    end = start + (LAYERS - 1) * stride + WIDTH * 4
    if (
        sorted(offsets.values()) != [i * stride for i in range(LAYERS)]
        or len(raw) not in (end, aligned(end))
    ):
        raise ValueError("Invalid SP vector offsets or payload size")

    result = bytearray()
    for name in names:
        values = struct.unpack_from(f"<{WIDTH}f", raw, start + offsets[name])
        length = math.sqrt(math.fsum(x * x for x in values))
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"Invalid norm for {name}")
        result.extend(struct.pack(f"<{WIDTH}f", *(x / length for x in values)))
    return bytes(result)


def normalized(source):
    # Bound reads even if a full model was selected by mistake.
    with source.open("rb") as f:
        raw = f.read(MAX_HEADER + LAYERS * (WIDTH * 4 + 4096) + 1)
    return source_sha256(raw), reference(raw)


def verify(source, prepared):
    digest, expected = normalized(source)
    with prepared.open("rb") as f:
        if expected != f.read(len(expected) + 1):
            raise ValueError("Prepared SP directions differ from the GGUF reference")
    return digest, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=source_path())
    parser.add_argument("--prepared", type=Path, default=Path("direction.bin"))
    args = parser.parse_args()
    digest, expected = verify(args.source, args.prepared)
    print(
        json.dumps(
            {
                "source_sha256": digest,
                "sha256_directions": hashlib.sha256(expected).hexdigest(),
                "layers": LAYERS,
                "elements": LAYERS * WIDTH,
                "different": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
