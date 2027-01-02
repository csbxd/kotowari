"""Verify the two BF16 releases independently of the indexer and delta codec.

python -m checks.checkpoint_pair --official ~/models/glimmer/BF16 --count-changed
Only --count-changed needs NumPy. No CUDA, network or writes to the checkpoints.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from checks.paths import MODEL

# The official SHA-256 list covers the 12 HF LFS shards and seven runtime
# assets at this revision. Coder393 publishes its own SHA256SUMS, including
# the DFlash-2 payload shared with the official assistant.
OFFICIAL_REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
OFFICIAL_LIST = "c6bf298f7bccbeea739951b30438f7e56035ea761330ded73bfe708d9945cd93"
CODER_REV = "3e1508a670e83a619ee9b7d932455bfc4b752ede"
CODER_LIST = "e78663de494014c0e985e81746fa8dbb6fe43227af3e3a91bda5abd53d1372dd"
INDEX = "model.safetensors.index.json"
DRAFT = "DFlash-2/model.safetensors"
CHUNK = 4 << 20
PROJECTIONS = {
    f"model.language_model.layers.{layer}.{op}_proj.weight": shape
    for layer in range(52)
    for op, shape in {
        "self_attn.q": [4096, 6656],
        "self_attn.k": [256, 6656],
        "self_attn.v": [256, 6656],
        "self_attn.o": [6656, 4096],
        "mlp.gate": [19968, 6656],
        "mlp.up": [19968, 6656],
        "mlp.down": [6656, 19968],
    }.items()
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    table = dict(items)
    require(len(items) == len(table), "Duplicate JSON field")
    return table


def pinned_list(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"Unrecognized manifest {path}")
    return {name: key for key, name in (line.split("  ") for line in raw.decode().splitlines())}


def check_file(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while part := f.read(CHUNK):
            h.update(part)
    require(h.hexdigest() == expected, f"SHA-256 mismatch for {path}")


def layout(stream):
    """Return header bytes hashed as-is, plus contiguous BF16 spans in disk order."""
    prefix = stream.read(8)
    n = int.from_bytes(prefix, "little")
    require(len(prefix) == 8 and 0 < n <= 1 << 20, "Invalid safetensors header length")
    raw = stream.read(n)
    require(len(raw) == n, "Truncated safetensors header")
    fields = json.loads(raw, object_pairs_hook=unique)
    fields.pop("__metadata__", None)
    rows = []
    for key, tensor in fields.items():
        shape = tensor["shape"]
        lo, hi = tensor["data_offsets"]
        require(
            tensor["dtype"] == "BF16"
            and isinstance(shape, list)
            and shape
            and all(type(x) is int and x > 0 for x in shape)
            and type(lo) is type(hi) is int
            and hi - lo == 2 * math.prod(shape)
            and (key not in PROJECTIONS or shape == PROJECTIONS[key]),
            f"Invalid BF16 tensor {key}",
        )
        rows.append((lo, hi, key, shape))
    rows.sort()
    cursor = 0
    for lo, hi, key, _ in rows:
        require(lo == cursor, f"Gap or overlap at {key}")
        cursor = hi
    require(rows and 8 + n + cursor == stream.seek(0, 2), "Payload size mismatch")
    stream.seek(8 + n)
    return prefix + raw, rows


def scan_pair(left, right, names, left_sha, right_sha, count_changed):
    """Read and hash each shard exactly once. Compare bit patterns, never floats."""
    if count_changed:
        import numpy as np

    totals = Counter()
    with left.open("rb") as a, right.open("rb") as b:
        header, rows = layout(a)
        other, peer = layout(b)
        require(rows == peer, f"Different layouts in {left.name}")
        require({r[2] for r in rows} == names, f"Index mismatch for {left.name}")
        h0, h1 = hashlib.sha256(header), hashlib.sha256(other)
        for lo, hi, key, _ in rows:
            candidate = key in PROJECTIONS
            group = "candidate" if candidate else "shared"
            totals[group + "_tensors"] += 1
            totals[group + "_bytes"] += hi - lo
            changed = False
            for off in range(lo, hi, CHUNK):
                n = min(hi - off, CHUNK)
                x, y = a.read(n), b.read(n)
                require(len(x) == len(y) == n, f"Truncated payload at {key}")
                h0.update(x)
                h1.update(y)
                if x != y:
                    require(candidate, f"Shared tensor differs at {key}, byte range [{off-lo}, {off-lo+n})")
                    changed = True
                    if count_changed:
                        totals["changed_words"] += int(
                            np.count_nonzero(np.frombuffer(x, "<u2") != np.frombuffer(y, "<u2"))
                        )
            totals["changed_tensors"] += changed
        require(h0.hexdigest() == left_sha, f"SHA-256 mismatch for {left}")
        require(h1.hexdigest() == right_sha, f"SHA-256 mismatch for {right}")
    return totals


def audit(official, coder, workers, count_changed):
    source = pinned_list(Path(__file__).with_name("official_bf16.sha256"), OFFICIAL_LIST)
    target = pinned_list(coder / "SHA256SUMS", CODER_LIST)
    shards = {name for name in source if name.endswith(".safetensors")}
    for root, release in ((official, source), (coder, target)):
        actual = {p.name for p in root.glob("*.safetensors")}
        require(actual == shards, f"Unexpected shard set at {root}")
        for name, digest in release.items():
            if name not in shards:
                check_file(root / name, digest)
    # The official main repo does not include a draft. If the operator also
    # installed one there, bind its payload to the same verified assistant.
    if (official / "DFlash-2").exists():
        for name in ("DFlash-2/config.json", DRAFT):
            check_file(official / name, target[name])
    with (coder / DRAFT).open("rb") as f:
        _, draft = layout(f)
    for name in source.keys() - shards - {"config.json"}:
        require(source[name] == target[name], f"Incompatible runtime asset {name}")
    configs = [
        json.loads((p / "config.json").read_bytes(), object_pairs_hook=unique) for p in (official, coder)
    ]
    require(configs[0] == configs[1], "Model configurations differ")
    index = json.loads((official / INDEX).read_bytes(), object_pairs_hook=unique)
    names = index["weight_map"]
    require(set(names.values()) == shards and PROJECTIONS.keys() <= names.keys(), "Incomplete index")

    def pair(name):
        keys = {k for k, v in names.items() if v == name}
        return scan_pair(official / name, coder / name, keys, source[name], target[name], count_changed)

    totals = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(pair, sorted(shards)):
            totals.update(part)
    size = totals["shared_bytes"] + totals["candidate_bytes"]
    require(size == index["metadata"]["total_size"], "Wrong model payload size")
    require(totals["candidate_tensors"] == len(PROJECTIONS) == 364, "Incomplete projection coverage")
    report = dict(
        official=dict(revision=OFFICIAL_REV, manifest_sha256=OFFICIAL_LIST, files=len(source)),
        coder=dict(revision=CODER_REV, manifest_sha256=CODER_LIST, files=len(target)),
        draft=dict(tensors=len(draft), bytes=draft[-1][1], sha256=target[DRAFT]),
        main=dict(shards=len(shards), tensors=len(names), bytes=size, words=size // 2),
        shared=dict(tensors=totals["shared_tensors"], bytes=totals["shared_bytes"], different_bits=0),
        candidate=dict(tensors=len(PROJECTIONS), bytes=totals["candidate_bytes"]),
        changed_tensors=totals["changed_tensors"],
        verified=True,
    )
    if count_changed:
        report["changed_words"] = totals["changed_words"]
        report["unchanged_words"] = size // 2 - totals["changed_words"]
    return report


def official_reference(root, workers):
    files = pinned_list(Path(__file__).with_name("official_bf16.sha256"), OFFICIAL_LIST)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda name: check_file(root / name, files[name]), files))
    return dict(repository="meta-models/Muse-Glimmer-1.5-30B", revision=OFFICIAL_REV,
                manifest_sha256=OFFICIAL_LIST, verified=True, files=len(files),
                bytes=sum((root / name).stat().st_size for name in files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--coder", type=Path, default=MODEL)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 13))
    parser.add_argument(
        "--count-changed", action="store_true", help="Count exact changed BF16 words with NumPy"
    )
    parser.add_argument("--reference-only", action="store_true",
                        help="Validate just the official direct load for verify_native.sh")
    args = parser.parse_args()
    if args.reference_only:
        print(json.dumps(official_reference(args.official, args.workers)))
    else:
        print(json.dumps(audit(args.official, args.coder, args.workers, args.count_changed), indent=2))


if __name__ == "__main__":
    main()
