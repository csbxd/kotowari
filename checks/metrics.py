"""Descriptive logit statistics only. Use checks.audit for numerical acceptance."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare_traces import VOCAB, read_manifest, require, sha


def nll(scores, ids):
    """Teacher-forced next-token NLL, excluding the last unlabelled position."""
    x = scores[:-1]
    return float((np.logaddexp.reduce(x, axis=1) - x[np.arange(len(x)), ids[1:]]).mean())


def statistics(name, ids, a, b):
    require(a.shape == b.shape == (len(ids), VOCAB), "Incompatible score rows")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite logits")
    norms = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    valid = norms > 0
    cos = (a[valid] * b[valid]).sum(1) / norms[valid]
    result = {
        "sample": name,
        "diagnostic_only": True,
        "positions": len(a),
        "cosine_rows": len(cos),
        "cosine": float(cos.mean()) if len(cos) else None,
        "worst_cosine": float(cos.min()) if len(cos) else None,
        "max_abs": float(np.max(np.abs(a - b))),
        "rmse": float(np.sqrt(((a - b) ** 2).mean())),
        "bit_equal": bool(np.array_equal(a.view("<u8"), b.view("<u8"))),
        "different": int(np.count_nonzero(a.view("<u8") != b.view("<u8"))),
        "argmax_same": int((a.argmax(1) == b.argmax(1)).sum()),
        "n": len(ids) - 1,
    }
    if len(ids) > 1:
        na, nb = nll(a, ids), nll(b, ids)
        result.update(
            engine_nll=na,
            baseline_nll=nb,
            d_nll=na - nb,
            engine_ppl=np.exp(na),
            baseline_ppl=np.exp(nb),
            d_ppl=np.exp(na) - np.exp(nb),
        )
    return result


def compare_native(oracle, merged):
    left, right = read_manifest(oracle), read_manifest(merged)
    for field in (
        "input_ids",
        "sha256_prompt",
        "sp",
        "sha256_directions",
        "sha256_image",
        "sha256_video",
        "logits_rows",
    ):
        require(left.get(field) == right.get(field), f"Incompatible {field}")
    rows = left["logits_rows"]
    ids = left["input_ids"]
    require(0 < rows <= len(ids) and right["first_logit_position"] == len(ids) - rows, "Bad logits range")

    def scores(root, manifest):
        key = "logits.bf16"
        raw = (root / key).read_bytes()
        require(
            manifest["shapes"][key] == [rows, VOCAB] and sha(raw) == manifest["sha256_tensors"][key],
            "Wrong logits shape or digest",
        )
        words = np.frombuffer(raw, "<u2").astype("<u4")
        return (words << 16).view("<f4").reshape(rows, VOCAB).astype("<f8")

    engine, native = scores(merged, right), scores(oracle, left)
    result = statistics(merged.name, ids[-rows:], engine, native)
    flips = []
    for row, (a, b) in enumerate(zip(engine, native, strict=True)):
        x, y = int(a.argmax()), int(b.argmax())
        if x != y:
            flips.append(
                {
                    "position": len(ids) - rows + row,
                    "engine_argmax": x,
                    "native_argmax": y,
                    "engine_top_ties": int((a == a[x]).sum()),
                    "native_top_ties": int((b == b[y]).sum()),
                    "candidates": [
                        {"id": token, "native": float(b[token]), "engine": float(a[token])}
                        for token in sorted((x, y))
                    ],
                }
            )
    result["argmax_differences"] = flips
    result.update(prompt_tokens=len(ids), sp=left["sp"], sha256_prompt=left["sha256_prompt"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", nargs="?")
    parser.add_argument("engine", nargs="?", default="out")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--merged", type=Path)
    args = parser.parse_args()
    if args.native or args.merged:
        if not args.native or not args.merged or args.baseline:
            parser.error("Use both --native DIR and --merged DIR on their own")
        print(json.dumps(compare_native(args.native, args.merged), allow_nan=False))
        return
    if not args.baseline:
        parser.error("Supply a raw baseline suffix or --native DIR --merged DIR")

    def load(path):
        return np.fromfile(path, dtype="<f4").reshape(-1, VOCAB).astype("<f8")

    for name in ("code", "reason", "zh"):
        prefix = f"tests/{name}."
        ids = np.fromfile(prefix + "bin", dtype="<i4")
        row = statistics(name, ids, load(prefix + args.engine), load(prefix + args.baseline))
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
