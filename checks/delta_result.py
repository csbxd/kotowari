"""Validate the independently captured release, conversion and switch records."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from .checkpoint_pair import CODER_LIST, OFFICIAL_LIST, require, unique


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def cpu(folder):
    pair = read(folder / "pair.json")
    build, verify = [read(folder / f"{key}.json") for key in ("build", "verify")]
    size = (folder / "weights.delta").stat().st_size
    require(
        pair["verified"] is True and pair["official"]["manifest_sha256"] == OFFICIAL_LIST
        and pair["coder"]["manifest_sha256"] == CODER_LIST and pair["shared"]["different_bits"] == 0
        and pair["main"]["words"] == 29_776_626_688 and pair["main"]["tensors"] == 1436,
        "Missing or unverified pair",
    )
    for kind, data in (("build", build), ("verify", verify)):
        require(
            data["mode"] == kind and data["patch_bytes"] == size
            and data["changed_words"] == pair["changed_words"] > 0
            and data["records"] == 416 and data["layers"] == 52
            and data["text_words"] == 27_854_780_928
            and data["text_words"] == data["patched_words"] + data["fixed_words"]
            and 2 * (data["patched_words"] - data["gate_words"]) == pair["candidate"]["bytes"]
            and data["offset_bytes"] * 64 == data["patched_words"]
            and 0 < data["max_record_bytes"] <= 78 << 20,
            f"Incomplete {kind} result",
        )
    require(verify["forward_mismatches"] == verify["reverse_mismatches"] == 0,
            "Weight round trip failed")
    return dict(patch_bytes=size, changed_words=pair["changed_words"], main_words=pair["main"]["words"])


def describe(times):
    require(times and all(math.isfinite(t) and t > 0 for t in times), "Invalid timings")
    p95 = sorted(times)[math.ceil(len(times) * 0.95) - 1]
    return dict(n=len(times), median_ms=statistics.median(times), p95_ms=p95,
                min_ms=min(times), max_ms=max(times), mean_ms=statistics.mean(times))


# Archived direct Coder393 worker at cap=1048576 and chunk=4096 on the target machine.
DIRECT_BYTES = [30_215_769_736, 30_213_192_328]


def peak_by_device(folder):
    samples = {}
    pid = (folder / "worker.pid").read_text().strip()
    with (folder / "memory.csv").open() as f:
        for _, proc, device, size in csv.reader(f, skipinitialspace=True):
            require(proc == pid and int(size) > 0, "Unexpected NVML record")
            samples.setdefault(device, []).append(int(size))
    require(len(samples) == 2, "Need worker samples from both devices")
    return sorted((dict(samples=len(values), peak_mib=max(values)) for values in samples.values()),
                  key=lambda row: row["peak_mib"], reverse=True)


def gpu(path):
    records = [json.loads(line, object_pairs_hook=unique) for line in path.read_text().splitlines()]
    audits = [r for r in records if "audit" in r]
    require([r["audit"] for r in audits] == [
        "official_first", "coder_first", "coder_after_roundtrips", "official_after_roundtrips"
    ], "Missing direct readback")
    for r in audits:
        require(
            r["different"] == 0 and r["text_tensors"] == 627 and r["vision_tensors"] == 809
            and r["text_words"] == 27_854_780_928 and r["vision_words"] == 1_921_845_760,
            "Incomplete weight comparison",
        )
    allocated = []
    for rank in (0, 1):
        snapshots = [r for r in records if "memory" in r and r["rank"] == rank]
        require([r["memory"] for r in snapshots] == ["before", "first_forward", "warm", "roundtrips", "end"],
                "Missing memory report")
        require(len({r["allocated"] for r in snapshots}) == 1, "GPU allocation changed")
        allocated.append(snapshots[0]["allocated"])
    require(allocated == DIRECT_BYTES, "Unexpected device allocation versus direct Coder393")
    timed = [r for r in records if "pair" in r]
    n = (len(timed) - 3) // 2
    expected = [(i, name) for i in range(n + 1) for name in ("official", "coder393")]
    require(n >= 2 and [(r["pair"], r["to"]) for r in timed] == expected + [(-1, "official")],
            "Wrong switch sequence")
    return dict(
        matched_passes=len(audits), allocated_bytes=allocated,
        first_ms={r["to"]: r["ms"] for r in timed if r["pair"] == 0},
        warm={k: describe([r["ms"] for r in timed if r["pair"] > 0 and r["to"] == k])
              for k in ("official", "coder393")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=Path)
    parser.add_argument("--gpu", type=Path)
    args = parser.parse_args()
    result = dict(cpu=cpu(args.cpu))
    if args.gpu:
        result["gpu"] = gpu(args.gpu)
        result["nvml"] = peak_by_device(args.gpu.parent)
        with (args.cpu / "weights.delta").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        require((args.cpu / "weights.delta.sha256").read_text().strip() == digest + "  weights.delta",
                "Delta file changed")
        result["sha256"] = digest
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
