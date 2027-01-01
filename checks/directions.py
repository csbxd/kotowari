"""Check the Rust SP input against the GGUF directory and an independent FP64 norm."""

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path

from checks.paths import MODEL

SOURCE = "9665431790c4797100c66a4c48a0e548ee8cb06e43db078e3841bfbdd9d165fe"
NAME = "Muse-Glimmer-1.5-30B-refusal-direction.gguf"
LAYERS, WIDTH = 51, 6656


def reference(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Wrong SP source file")
    if struct.unpack_from("<4sIQQ", raw) != (b"GGUF", 3, LAYERS, 3):
        raise ValueError("Wrong GGUF version or counts")
    # Pin the whole artifact, then independently resolve the named tensors.
    cursor = raw.index(b"direction.1") - 8
    offsets = {}
    for _ in range(LAYERS):
        (size,) = struct.unpack_from("<Q", raw, cursor)
        cursor += 8
        name = raw[cursor : cursor + size].decode("ascii")
        cursor += size
        dims, width, kind, offset = struct.unpack_from("<IQIQ", raw, cursor)
        if (dims, width, kind) != (1, WIDTH, 0) or name in offsets:
            raise ValueError("Invalid or duplicate SP vector")
        offsets[name] = offset
        cursor += 24
    start = (cursor + 31) // 32 * 32
    result = bytearray()
    for layer in range(1, LAYERS + 1):
        values = struct.unpack_from(f"<{WIDTH}f", raw, start + offsets[f"direction.{layer}"])
        length = math.sqrt(math.fsum(x * x for x in values))
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"Invalid norm at layer {layer}")
        result.extend(struct.pack(f"<{WIDTH}f", *(x / length for x in values)))
    return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(os.getenv("KOTOWARI_DIRECTION_FILE", MODEL.parent / NAME))
    )
    parser.add_argument("--prepared", type=Path, default=Path("direction.bin"))
    args = parser.parse_args()
    expected = reference(args.source.read_bytes())
    if expected != args.prepared.read_bytes():
        raise ValueError("Prepared SP directions differ from the GGUF reference")
    print(
        json.dumps(
            {
                "source_sha256": SOURCE,
                "sha256_directions": hashlib.sha256(expected).hexdigest(),
                "layers": LAYERS,
                "elements": LAYERS * WIDTH,
                "different": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
