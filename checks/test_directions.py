"""Independent SP direction checks on CPU, with no model files."""

import hashlib
import io
import os
import struct
import unittest
from unittest.mock import Mock, patch

from checks import directions as sp


def fixture(alignment=32):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    def pad(buffer):
        buffer.extend(bytes(-len(buffer) % alignment))

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, sp.LAYERS, 5))
    header += text("general.name") + struct.pack("<I", 8) + text("direction.1")
    header += text("controlvector.layer_count") + struct.pack("<II", 4, sp.LAYERS)
    header += text("controlvector.model_hint") + struct.pack("<I", 8) + text("muse-glimmer")
    header += text("general.architecture") + struct.pack("<I", 8) + text("controlvector")
    header += text("general.alignment") + struct.pack("<II", 4, alignment)
    # Directory is reversed, data is rotated, and each layer has a distinct unit axis.
    data = bytearray()
    offsets = {}
    for i in [*range(2, sp.LAYERS + 1), 1]:
        offsets[i] = len(data)
        data += bytes(sp.WIDTH * 4)
        struct.pack_into("<f", data, offsets[i] + i * 4, -2.0)
        pad(data)
    for i in reversed(range(1, sp.LAYERS + 1)):
        header += text(f"direction.{i}") + struct.pack("<IQIQ", 1, sp.WIDTH, 0, offsets[i])
    pad(header)
    return header + data, len(header)


class DirectionTest(unittest.TestCase):
    def test_directory_order_and_optional_pin(self):
        raw, _ = fixture(4096)
        digest = hashlib.sha256(raw).hexdigest()
        target = bytearray(sp.LAYERS * sp.WIDTH * 4)
        for i in range(1, sp.LAYERS + 1):
            struct.pack_into("<f", target, ((i - 1) * sp.WIDTH + i) * 4, -1.0)
        source, prepared = Mock(), Mock()
        source.open.side_effect = lambda _: io.BytesIO(raw)
        prepared.open.side_effect = lambda _: io.BytesIO(target)
        with patch.dict(os.environ, KOTOWARI_DIRECTION_SHA256=digest.upper()):
            self.assertEqual(sp.verify(source, prepared), (digest, target))
            prepared.open.side_effect = lambda _: io.BytesIO(target[:-1])
            with self.assertRaisesRegex(ValueError, "differ"):
                sp.verify(source, prepared)
        with patch.dict(os.environ, KOTOWARI_DIRECTION_SHA256="0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sp.verify(source, prepared)

    def test_reject_malformed_data(self):
        raw, start = fixture()
        for bad in (
            raw[:-1],
            raw + bytes(4),
            raw.replace(b"muse-glimmer", b"wrong-model-"),
            raw.replace(b"direction.2\x01", b"direction.1\x01"),
            raw.replace(struct.pack("<Q", sp.WIDTH * 4), bytes(8), 1),
        ):
            with self.assertRaises(ValueError):
                sp.reference(bad)
        for value in (0.0, float("nan"), float("inf")):
            struct.pack_into("<f", raw, start + 2 * 4, value)
            with self.assertRaisesRegex(ValueError, "norm"):
                sp.reference(raw)


if __name__ == "__main__":
    unittest.main()
