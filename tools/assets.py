"""Validate and normalize the control directions for the SP alias."""

import hashlib
import struct
from pathlib import Path

import numpy as np

from kotowari.paths import DIRECTION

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


if __name__ == "__main__":
    data = directions()
    data.tofile("direction.bin.tmp")
    Path("direction.bin.tmp").replace("direction.bin")
