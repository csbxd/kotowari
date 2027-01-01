"""Recompute a strict native replay verdict and check opt-in end-to-end reports.

No cosine, top-1, perplexity or tolerance is used for numerical acceptance.
Checks are scoped to the supplied artifacts. Run from the repository root.
"""

import argparse
import json
from pathlib import Path

from .compare_traces import require, unique
from .native_text_coverage import run as coverage

RELEASE = "3e1508a670e83a619ee9b7d932455bfc4b752ede"
MANIFEST = "e78663de494014c0e985e81746fa8dbb6fe43227af3e3a91bda5abd53d1372dd"


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def model(record):
    require(
        record["verified"] is True
        and record["revision"] == RELEASE
        and record["manifest_sha256"] == MANIFEST
        and record["files"] == 23
        and record["bytes"] == 65_126_139_792,
        "Wrong or incomplete Coder393 BF16 checkpoint",
    )


def native(folder):
    model(read(folder / "model.json"))
    (baseline,) = (folder / "native").glob("*/manifest.json")
    report = coverage(
        argparse.Namespace(
            native=baseline.parent,
            merged=folder / "merged",
            replay=folder / "replay.json",
            tree=folder / "tree.json",
            linear=folder / "linear.json",
            attention=folder / "attention.json",
            cuda=folder / "ranks/0",
            blas_dir=Path("build/blas"),
            require_paired=True,
            legacy_summary=False,
        )
    )
    require(report == read(folder / "coverage.json"), "Coverage changed since capture")
    require(
        report["status"] == "reproduced" and report["binding"] == "native_digest",
        "A native trace is unresolved or missing digests",
    )
    require(report["same_inputs"]["unexplained"] == 0, "Unexplained same-input differences")
    source = read(baseline)
    if source["sp"]:
        from .directions import LAYERS, SOURCE, WIDTH

        directions = read(folder / "directions.json")
        require(
            directions["source_sha256"] == SOURCE
            and directions["sha256_directions"] == source["sha256_directions"]
            and directions["layers"] == LAYERS
            and directions["elements"] == LAYERS * WIDTH
            and directions["different"] == 0,
            "SP reference does not match the independently normalized GGUF",
        )
    if "sha256_video" in source:
        clip = read(folder / "video.json")
        require(
            clip["sha256_tensors"]["normalized.bf16"] == source["sha256_video"]
            and not clip["preprocess_only"]
            and clip["checkpoint_sha256"]["SHA256SUMS"] == MANIFEST,
            "Missing or incompatible recorded video features",
        )
    if "sha256_image" in source:
        snapshot = vision(read(folder / "vision.json"))
        require(
            snapshot["status"] == "bit_exact" and snapshot["stages"] == 463,
            "The paired text comparison requires exactly equal image features",
        )
    return dict(
        tokens=report["tokens"],
        sp=report["sp"],
        logits=report["end_to_end"]["logits"],
        same_inputs=report["same_inputs"],
    )


def vision(record):
    """Accept only complete bitwise comparisons or explicitly replayed reductions."""
    from .native_vision import layout, reproduced_reduction

    [[t, h, w]] = record["image_grid_thw"]
    fields = record["fields"]
    require(
        t == 1 and not record["preprocess_only"] and fields.keys() == layout(h, w).keys(),
        "Incomplete vision stage coverage",
    )
    replay = "local_divergences" in record
    changed, local = [], []
    for name, row in fields.items():
        for item in [row, row["same_operands"]] if replay else [row]:
            require(
                "error" not in item
                and item.get("nonfinite_pairs") == 0
                and type(item.get("different")) is int
                and item["different"] >= 0
                and item.get("exact") is (item["different"] == 0),
                f"Invalid vision comparison at {name}",
            )
        if row["different"]:
            changed.append(name)
        if replay and row["same_operands"]["different"]:
            local.append(name)
    require(
        record["strict_bit_exact"] is (not changed)
        and record["first_divergence"] == next(iter(changed), None),
        "Invalid direct verdict",
    )
    require(set(local) == set(record.get("local_divergences", [])), "Inconsistent replay verdict")
    if changed or local:
        checks = record.get("reduction_checks", {})
        require(
            changed
            and local
            and record["status"] == "reproduced_by_reduction"
            and not record["unexplained_local"]
            and checks.keys() == set(local)
            and all(reproduced_reduction(k, checks[k]) for k in local),
            "Unexplained vision differences",
        )
    else:
        require(record["status"] == "bit_exact", "Expected an exact vision result")
    return dict(
        stages=len(fields),
        tokens=h * w // 4,
        status=record["status"],
        direct_changed=len(changed),
        reproduced=len(local),
    )


def slot(record):
    require(record["passed"] is True and record["vocab"] == 202048, "Worker failed")
    cases = record["cases"]

    def one(name, **params):
        (value,) = (c for c in cases if c["case"] == name and all(c[k] == v for k, v in params.items()))
        return value

    def match(a, b, *, scores_only=False):
        require(a["tokens"] == b["tokens"], "Different generated lengths")
        if scores_only:
            require(
                a["tokens"] == 0 and a["tokens_sha256"] is b["tokens_sha256"] is None,
                "Unexpected sampling in a prefill-only case",
            )
        else:
            require(a["tokens"] > 0, "Missing generated tokens")
        for field in ("scores_sha256",) if scores_only else ("scores_sha256", "tokens_sha256"):
            require(
                isinstance(a[field], str) and len(a[field]) == 64 and a[field] == b[field],
                f"{a['case']} changed {field}",
            )

    for name in ("coder393", "coder393-sp"):
        append = one("turn_append", model=name)
        require(append["timing"]["cache_n"] > 2048, "No cross-window hit")
        match(append, one("turn_repeat", model=name))
        match(append, one("turn_append_cold", model=name))
        match(one("turn_edit", model=name), one("turn_edit_cold", model=name))
    for name in ("plain", "salt", "key", "sp", "sp_half", "sp_zero", "plain_again"):
        first = one(name)
        require(first["timing"]["cache_n"] == 0, "Cache namespace leaked")
        repeat = one(name + "_repeat")
        require(repeat["timing"]["cache_n"] > 0, "No namespace hit")
        match(first, repeat, scores_only=True)
    match(one("plain"), one("plain_again"), scores_only=True)
    match(one("plain"), one("sp_zero"), scores_only=True)
    require(
        len({one(k)["scores_sha256"] for k in ("plain", "sp_half", "sp")}) == 3,
        "The projection strengths were not distinguished",
    )
    match(one("cancel_resume"), one("cancel_cold"))
    for name in ("png", "jpeg"):
        match(one(name), one(name + "_repeat"))
    match(one("png_text_edit"), one("png_text_cold"))
    match(one("png_swap"), one("png_swap_cold"))
    match(one("pack64"), one("pack64_cold"), scores_only=True)
    match(one("mixed"), one("mixed_cold"))
    match(one("frame_edit"), one("frame_cold"))
    match(one("frame_edit"), one("frame_repeat"))
    require(
        one("mixed")["scores_sha256"] != one("frame_edit")["scores_sha256"],
        "Changing only the second frame did not affect scores",
    )
    for name in ("greedy", "filters", "penalties", "unbounded_k", "single"):
        match(one(name, spec="off"), one(name, spec="dflash"))
    return {"scenarios": len(cases), "vocabulary": record["vocab"]}


def api(record):
    from .harness import SECTIONS, invalid_cases

    require(set(record["selected"]) == set(SECTIONS), "Incomplete harness run")
    required = {"ready", "after", "unauthenticated", *SECTIONS}
    required -= {"errors", "tools"}
    required.update({"opencode.read", "codex.read", "chat.tool", "responses.tool", "namespace.tool"})
    required.update("reject." + case[0] for case in invalid_cases())
    require(required <= record["checks"].keys(), "Missing harness cases")
    require(record["checks_ok"] and all(c["ok"] for c in record["checks"].values()), "Protocol failure")
    answers = {"chat.inline_tool", "history.chat", "vision.sp", "video.ab", "video.aa", "video.ba.sp"}
    answers.update(f"vision.{order}" for order in ("A", "B", "AB", "BA"))
    for client in ("codex", "opencode"):
        answers.update({client, f"{client}.appended", f"{client}.reasoning_observed"})
    for tool in ("opencode.read", "codex.read", "chat.tool", "responses.tool", "namespace"):
        answers.update({f"{tool}.argument", f"{tool}.reply"})
    require(answers <= record["answers"].keys(), "Missing tool, reasoning or media answer")
    require(
        record["answers_ok"] and all(value is True for value in record["answers"].values()),
        "A model answer differed",
    )
    return dict(
        checks=len(record["checks"]), requests=len(record["requests"]), answers=len(record["answers"])
    )


def step_scores(record):
    require(
        record["test"] == "step_scores" and record["passed"] is True and record["vocab"] == 202048,
        "Invalid target score test",
    )
    cases = {c["case"]: c for c in record["cases"]}
    expected = {
        "plain": (2045, 8),
        "sp": (2045, 16),
        "sp_zero": (2045, 8),
        "plain_again": (2045, 16),
        "stripe": (4093, 8),
        "split": (8189, 16),
        "long": (65533, 8),
        "filters": (None, 8),
    }
    if "million" in cases:
        expected["million"] = (1_048_576 - 40, 8)
        expected["retrieval"] = (1_048_576 - 40, 8)
        require(cases["million"]["rows"] == 40, "Incomplete maximum context")
    require(
        len(record["cases"]) == len(expected) and cases.keys() == expected.keys(),
        "Missing or duplicate target score scenarios",
    )
    rows = 0
    for name, (prefix, width) in expected.items():
        case = cases[name]
        alias = "coder393-sp" if name in ("sp", "sp_zero") else "coder393"
        require(case["model"] == alias and case["scale"] == int(name == "sp"), "Wrong alias or scale")
        n = case["prompt"]
        require(n > 0 and (prefix is None or n == prefix) and case["width"] == width, "Wrong boundary")
        require(case["draft_cached"] == n, "DFlash did not restore all prompt positions")
        if name == "million":
            require(1_000_000 <= case["serial_cached"] <= n - 4096, "Incorrect fork across 1M prefix")
        else:
            require(case["serial_cached"] == 0, "Unexpected cold cache hit")
        seen = restarts = 0
        late_multi = False
        for limit, count in case["blocks"]:
            expected_limit = min(64 - (n + seen - 1) % 64, width, 40 - seen) if seen else 1
            require(limit == expected_limit and 1 <= count <= limit, "Invalid committed score count")
            late_multi |= seen > 16 and count > 1
            seen += count
            restarts += count < limit and seen < case["rows"]
        require(5 < seen == case["rows"] <= 40 and case["restarts"] == restarts, "Missing rows")
        require(seen == 40 or case["eos"] is True, "Truncated target score comparison")
        if name == "million":
            require(late_multi, "No late multi-row commit near capacity")
        require(len(bytes.fromhex(case["scores_sha256"])) == 32, "Bad target row digest")
        rows += seen
    require(cases["filters"]["restarts"] > 0, "No speculative rejection")
    digest = cases["plain"]["scores_sha256"]
    require(
        digest == cases["sp_zero"]["scores_sha256"] == cases["plain_again"]["scores_sha256"]
        and digest != cases["sp"]["scores_sha256"],
        "SP contaminated the base model",
    )
    return {
        "scenarios": len(cases),
        "rows": rows,
        "elements": rows * record["vocab"],
        "full_context": "million" in cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="append", type=Path, default=[])
    parser.add_argument("--vision", action="append", type=Path, default=[])
    parser.add_argument("--slot", type=Path)
    parser.add_argument("--api", type=Path)
    parser.add_argument("--step-scores", type=Path)
    args = parser.parse_args()
    if not (args.native or args.vision or args.slot or args.api or args.step_scores):
        parser.error("supply --native DIR, --vision FILE, --slot FILE, --step-scores FILE or --api FILE")
    report = {}
    if args.native:
        report["native"] = [native(path) for path in args.native]
    if args.vision:
        report["vision"] = [vision(read(path)) for path in args.vision]
    if args.slot:
        report["slot"] = slot(read(args.slot))
    if args.api:
        report["api"] = api(read(args.api))
    if args.step_scores:
        report["step_scores"] = step_scores(read(args.step_scores))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
