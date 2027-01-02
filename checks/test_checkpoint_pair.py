"""Small CPU fixtures for the independent two-checkpoint audit."""

import hashlib
import io
import importlib.util
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from checks import checkpoint_pair as pair


def shard(header, payload):
    header = header.encode() if isinstance(header, str) else json.dumps(header).encode()
    return struct.pack("<Q", len(header)) + header + payload


class CheckpointPairTest(unittest.TestCase):
    def test_release_map(self):
        paths = pair.pinned_list(Path(pair.__file__).with_name("official_bf16.sha256"), pair.OFFICIAL_LIST)
        self.assertEqual(len(paths), 19)
        self.assertEqual(len(pair.PROJECTIONS), 364)
        self.assertEqual(sum(n * k for n, k in pair.PROJECTIONS.values()), 23_746_052_096)
        self.assertNotIn("model.language_model.layers.0.self_attn.gate_proj.weight", pair.PROJECTIONS)

    def test_invalid_spans(self):
        one = '{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}'
        good = '{"x":' + one + "}"
        for header, data in (
            (good, bytes(5)),
            (good, bytes(3)),
            (good.replace("BF16", "F16"), bytes(4)),
            (good.replace("[2]", "[3]"), bytes(4)),
            (good.replace("[0,4]", "[1,5]"), bytes(5)),
            ('{"x":' + one + ',"y":' + one + "}", bytes(8)),
            ('{"x":' + one + ',"x":' + one + "}", bytes(4)),
        ):
            with self.subTest(header=header, length=len(data)), self.assertRaises(ValueError):
                pair.layout(io.BytesIO(shard(header, data)))

    def test_mutation_scope_and_digests(self):
        header = {
            "shared": dict(dtype="BF16", shape=[2], data_offsets=[4, 8]),
            "candidate": dict(dtype="BF16", shape=[2], data_offsets=[0, 4]),
        }
        # Distinguish BF16 positive and negative zero in either tensor.
        zero = shard(header, bytes(8))
        changed = shard(header, struct.pack("<4H", 0, 0x8000, 0, 0))
        wrong = shard(header, struct.pack("<4H", 0, 0, 0, 0x8000))
        with TemporaryDirectory() as root, patch.dict(pair.PROJECTIONS, {"candidate": [2]}):
            a, b = Path(root) / "a", Path(root) / "b"
            a.write_bytes(zero)
            b.write_bytes(changed)
            left = hashlib.sha256(zero).hexdigest()
            right = hashlib.sha256(changed).hexdigest()
            stats = pair.scan_pair(a, b, set(header), left, right, False)
            self.assertEqual(stats["shared_bytes"], 4)
            self.assertEqual(stats["candidate_bytes"], 4)
            self.assertEqual(stats["changed_tensors"], 1)
            if importlib.util.find_spec("numpy") is not None:
                self.assertEqual(pair.scan_pair(a, b, set(header), left, right, True)["changed_words"], 1)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pair.scan_pair(a, b, set(header), left, left, False)
            with self.assertRaisesRegex(ValueError, "Index mismatch"):
                pair.scan_pair(a, b, {"candidate"}, left, right, False)
            b.write_bytes(wrong)
            with self.assertRaisesRegex(ValueError, "Shared tensor differs"):
                pair.scan_pair(a, b, set(header), left, hashlib.sha256(wrong).hexdigest(), False)


if __name__ == "__main__":
    unittest.main()
