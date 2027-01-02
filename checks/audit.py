"""Recompute a strict native replay verdict and check opt-in end-to-end reports.

No cosine, top-1, perplexity or tolerance is used for numerical acceptance.
Checks are scoped to the supplied artifacts. Run from the repository root.
"""

import argparse
import json
from pathlib import Path

from .checkpoint_pair import OFFICIAL_LIST, OFFICIAL_REV, pinned_list
from .compare_traces import VOCAB, require, unique
from .native_text_coverage import check_digest, run as coverage

RELEASE = "3e1508a670e83a619ee9b7d932455bfc4b752ede"
MANIFEST = "e78663de494014c0e985e81746fa8dbb6fe43227af3e3a91bda5abd53d1372dd"


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def model(record):
    if record["revision"] == OFFICIAL_REV:
        require(
            record["verified"] is True and record["manifest_sha256"] == OFFICIAL_LIST
            and record["files"] == 19 and record["bytes"] == 59_581_798_762,
            "Wrong or incomplete official BF16 checkpoint",
        )
        return
    require(
        record["verified"] is True
        and record["revision"] == RELEASE
        and record["manifest_sha256"] == MANIFEST
        and record["files"] == 23
        and record["bytes"] == 65_126_139_792,
        "Wrong or incomplete Coder393 BF16 checkpoint",
    )


def native(folder):
    checkpoint = read(folder / "model.json")
    model(checkpoint)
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
    if checkpoint["revision"] == OFFICIAL_REV:
        hashes = pinned_list(Path(__file__).with_name("official_bf16.sha256"), OFFICIAL_LIST)
        require(source["sha256_config"] == hashes["config.json"]
                and source["sha256_index"] == hashes["model.safetensors.index.json"],
                "Wrong official reference metadata")
    if source["sp"]:
        import hashlib

        from .directions import LAYERS, WIDTH, normalized, source_path

        digest, vectors = normalized(source_path())
        directions = read(folder / "directions.json")
        require(
            directions["source_sha256"] == digest
            and directions["sha256_directions"] == hashlib.sha256(vectors).hexdigest()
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


def vision(record, *, native16=None):
    """Accept only complete bitwise comparisons or explicitly replayed reductions."""
    import hashlib
    import math
    import re

    from .native_vision import CHECKPOINT_HASHES, SOURCE_HASHES, VERSIONS, layout, reproduced_reduction

    [[t, h, w]] = record["image_grid_thw"]
    fields = record["fields"]
    shapes = layout(h, w)
    require(
        t == 1 and record["preprocess_only"] is False and fields.keys() == shapes.keys(),
        "Incomplete vision stage coverage",
    )
    replay = "local_divergences" in record
    if native16 is not None:

        def bound(path, key):
            data = path.read_bytes()
            require(hashlib.sha256(data).hexdigest() == record.get(key), f"Unbound {key}")
            return json.loads(data, object_pairs_hook=unique)

        direct_path, replay_path = native16
        direct = bound(direct_path, "reference_manifest_sha256")
        paired = bound(replay_path, "replay_manifest_sha256")
        hashes = paired.pop("replay_sha256", None)
        checks = paired.pop("reduction_checks", None)
        require(
            replay
            and all(
                k not in direct and record.get(k, False) is None
                for k in ("eager_head_batch", "head_batch_scope")
            )
            and direct.get("attention") == "eager"
            and direct.get("device", "").startswith("cuda")
            and direct.get("preprocess_only") is False
            and direct.get("replay_sha256", False) is None
            and direct.get("image_grid_thw") == record["image_grid_thw"]
            and direct.get("image_tokens") == h * w // 4
            and direct.get("shapes") == shapes
            and direct.get("implementation_sha256") == SOURCE_HASHES
            and direct.get("checkpoint_sha256") == CHECKPOINT_HASHES
            and re.fullmatch("[0-9a-f]{64}", direct.get("source_sha256", ""))
            and all(direct.get("versions", {}).get(k, "").split("+")[0] == v for k, v in VERSIONS.items())
            and {**paired, "replay_sha256": None} == direct
            and isinstance(checks, dict)
            and checks == record.get("reduction_checks")
            and isinstance(hashes, dict)
            and hashes.keys() == shapes.keys(),
            "Expected matching unsplit native 16-head direct and replay captures",
        )
    changed, local = [], []
    for name, shape in shapes.items():
        row = fields[name]
        require(("same_operands" in row) == replay, f"Incomplete replay at {name}")
        for item in [row, row["same_operands"]] if replay else [row]:
            if native16 is not None:
                require(
                    isinstance(hashes[name], str)
                    and re.fullmatch("[0-9a-f]{64}", hashes[name])
                    and item.get("actual_sha256") == hashes[name],
                    f"Unbound worker tensor at {name}",
                )
            require(
                "error" not in item
                and item.get("nonfinite_pairs") == 0
                and type(item.get("different")) is int
                and 0 <= item["different"] <= math.prod(shape)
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
    if native16 is not None:
        require(
            record["local_divergences"] == local
            and record.get("inherited_count") == len(set(changed) - set(local))
            and record.get("unexplained_local") == []
            and checks.keys() == set(local),
            "Inconsistent native replay coverage",
        )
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
        **({"native_heads": 16} if native16 is not None else {}),
    )


def slot(record):
    require(
        record["test"] == "slot_gpu" and record["passed"] is True and record["vocab"] == VOCAB,
        "Invalid worker test",
    )
    cases = record["cases"]
    checked = set()

    def one(name, **params):
        hits = [i for i, c in enumerate(cases) if c["case"] == name and params.items() <= c.items()]
        require(len(hits) == 1, f"Missing or duplicate worker case {name} {params}")
        checked.add(hits[0])
        value = cases[hits[0]]
        if name not in ("cancelled", "vision_inputs"):
            check_digest(value["scores_sha256"])
            require(type(value["tokens"]) is int and value["tokens"] >= 0, "Invalid generated length")
            if value["tokens"]:
                check_digest(value["tokens_sha256"])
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
            require(a[field] == b[field], f"{a['case']} changed {field}")

    for name in ("coder393", "coder393-sp"):
        seed = one("turn_seed", model=name)
        require(
            seed["tokens"] > 0 and seed["timing"]["cache_n"] == 0 and seed["timing"]["prompt_n"] > 4096,
            "Invalid seed turn",
        )
        append = one("turn_append", model=name)
        require(append["timing"]["cache_n"] > 2048, "No cross-window hit")
        match(append, one("turn_repeat", model=name))
        match(append, one("turn_append_cold", model=name))
        match(one("turn_edit", model=name), one("turn_edit_cold", model=name))
    projected = {"sp": 1, "sp_half": 0.5, "sp_zero": 0}
    for name in ("plain", "salt", "key", *projected, "plain_again"):
        model = "coder393-sp" if name in projected else "coder393"
        params = dict(model=model, scale=projected.get(name, 0), spec="off")
        first = one(name, **params)
        require(first["timing"]["cache_n"] == 0, "Cache namespace leaked")
        repeat = one(name + "_repeat", **params)
        require(
            repeat["timing"]["cache_n"] == first["timing"]["prompt_n"] > 0
            and repeat["timing"]["prompt_n"] == 0,
            "Incomplete namespace hit",
        )
        match(first, repeat, scores_only=True)
    for name in ("salt", "key", "plain_again", "sp_zero"):
        match(one("plain"), one(name), scores_only=True)
    require(
        len({one(k)["scores_sha256"] for k in ("plain", "sp_half", "sp")}) == 3,
        "The projection strengths were not distinguished",
    )
    resumed = one("cancel_resume")
    require(one("cancelled")["committed"] == resumed["timing"]["cache_n"] == 4096, "Bad resume")
    match(resumed, one("cancel_cold"))
    image = one("vision_inputs")
    require(image["image_tokens"] > 0 and image["start"] >= 0, "Invalid image fixture")
    for name in ("png", "jpeg"):
        match(one(name), one(name + "_repeat"))
    reencoded = one("png_reencoded")
    match(one("png"), reencoded)
    require(
        reencoded["timing"]["prompt_n"] == 0
        and reencoded["timing"]["cache_n"] == one("png_repeat")["timing"]["cache_n"] > 0,
        "Equivalent PNG payloads did not restore the same checkpoint",
    )
    match(one("png_text_edit"), one("png_text_cold"))
    match(one("png_swap"), one("png_swap_cold"))
    require(one("png_swap")["scores_sha256"] != one("png")["scores_sha256"], "Stale image scores")
    match(one("small48"), one("still"), scores_only=True)
    match(one("pack64"), one("pack64_cold"), scores_only=True)
    match(one("mixed"), one("mixed_cold"))
    match(one("frame_edit"), one("frame_cold"))
    match(one("frame_edit"), one("frame_repeat"))
    require(
        one("mixed")["scores_sha256"] != one("frame_edit")["scores_sha256"],
        "Changing only the second frame did not affect scores",
    )
    for name in ("greedy", "filters", "penalties", "unbounded_k", "single"):
        serial = one(name, spec="off")
        require(serial["tokens"] > 5, "Ended before speculative verification")
        match(serial, one(name, spec="dflash"))
    require(len(checked) == len(cases), "Unexpected worker scenarios")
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


def step_scores(record, *, require_full=False):
    require(
        record["test"] == "step_scores" and record["passed"] is True and record["vocab"] == VOCAB,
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
    if require_full or "million" in cases:
        expected["million"] = (1_048_576 - 40, 8)
        expected["retrieval"] = (1_048_576 - 40, 8)
    require(
        len(record["cases"]) == len(expected) and cases.keys() == expected.keys(),
        "Missing or duplicate target score scenarios",
    )
    rows = 0
    counts = ("prompt", "width", "serial_cached", "draft_cached", "rows", "restarts")
    cold_fields = ("cold_cached", "cold_rows", "cold_scores_sha256")
    for name, (prefix, width) in expected.items():
        case = cases[name]
        require(
            type(case["eos"]) is bool
            and type(case["scale"]) in (int, float)
            and all(type(case[k]) is int for k in counts),
            "Invalid target score metadata",
        )
        alias = "coder393-sp" if name in ("sp", "sp_zero") else "coder393"
        require(case["model"] == alias and case["scale"] == int(name == "sp"), "Wrong alias or scale")
        n = case["prompt"]
        require(n > 0 and (prefix is None or n == prefix) and case["width"] == width, "Wrong boundary")
        require(case["draft_cached"] == n, "DFlash did not restore all prompt positions")
        if name == "million":
            require(1_000_000 <= case["serial_cached"] <= n - 4096, "Incorrect fork across 1M prefix")
            require(
                type(case.get("cold_cached")) is int and case["cold_cached"] == 0,
                "Missing or reused cold full-context fork",
            )
            require(
                type(case.get("cold_rows")) is int and case["cold_rows"] == case["rows"],
                "Different row count for cold full-context fork",
            )
            require(
                check_digest(case.get("cold_scores_sha256")) == case["scores_sha256"],
                "Cold full-context fork changed target scores",
            )
        else:
            require(case.keys().isdisjoint(cold_fields), "Unexpected full-context fork comparison")
            require(case["serial_cached"] == 0, "Unexpected cold cache hit")
        seen = restarts = 0
        late_multi = False
        # Internal prompts start three positions before the boundary. At
        # capacity the worker measures progress from the prompt instead.
        late_after = 16 if name == "million" else 3 + 16
        for limit, count in case["blocks"]:
            expected_limit = min(64 - (n + seen - 1) % 64, width, 40 - seen) if seen else 1
            require(
                type(limit) is int
                and type(count) is int
                and limit == expected_limit
                and 1 <= count <= limit,
                "Invalid committed score count",
            )
            late_multi |= seen > late_after and count > 1
            seen += count
            restarts += count < limit and seen < case["rows"]
        require(5 < seen == case["rows"] <= 40 and case["restarts"] == restarts, "Missing rows")
        require(seen == 40 or case["eos"] is True, "Truncated target score comparison")
        if name == "million":
            require(seen == 40, "Incomplete maximum context")
        if name not in ("filters", "retrieval"):
            require(late_multi, f"No late multi-row commit in {name}")
        check_digest(case["scores_sha256"])
        rows += seen
    require(cases["filters"]["restarts"] > 0, "No speculative rejection")
    require(
        all(
            cases["plain"][key] == cases["sp_zero"][key] == cases["plain_again"][key]
            for key in ("scores_sha256", "rows", "eos")
        )
        and cases["plain"]["scores_sha256"] != cases["sp"]["scores_sha256"],
        "SP contaminated the base model",
    )
    return {
        "scenarios": len(cases),
        "rows": rows,
        "elements": rows * record["vocab"],
        "full_context": "million" in cases,
    }


def state(record, scores):
    """Check the diagnostic worker's metadata against the actual restore positions."""
    step_scores(scores, require_full=True)
    cases = {c["case"]: c for c in scores["cases"]}
    archive, edit = cases["retrieval"], cases["million"]
    cut, n = edit["serial_cached"], edit["prompt"]
    sizes = {
        "global_kv": 2 * 13 * 2 * n * 128 * 2,
        "swa_kv": 2 * 39 * 2 * 2064 * 128 * 2,
        "draft_kv": 2 * 5 * 2 * 2048 * 512 * 2,
        "logits": VOCAB * 4,
    }
    expected = {
        "test": "state",
        "passed": True,
        "prompt": n,
        "restored": [archive["serial_cached"], archive["draft_cached"], cut,
                     edit["draft_cached"], edit["cold_cached"]],
        "bytes": sizes,
        "bytes_per_state": sum(sizes.values()),
        "edited_prefix_bytes": 2 * 13 * 2 * cut * 128 * 2,
        "changed_controls": ["global_kv", "logits"],
        "equal_pairs": [[0, 1], [2, 3], [2, 4]],
    }
    # Compare canonical JSON, keeping booleans, floats and integer counts distinct.
    require(
        json.dumps(record, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "Mismatched full-context KV trace",
    )
    return dict(pairs=3, compared_bytes=3 * expected["bytes_per_state"],
                edited_prefix_bytes=expected["edited_prefix_bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="append", type=Path, default=[])
    parser.add_argument("--vision", action="append", type=Path, default=[])
    parser.add_argument(
        "--vision-native16",
        action="append",
        nargs=3,
        type=Path,
        default=[],
        metavar=("REPORT", "DIRECT_MANIFEST", "REPLAY_MANIFEST"),
    )
    parser.add_argument("--slot", action="append", type=Path, default=[])
    parser.add_argument("--api", action="append", type=Path, default=[])
    parser.add_argument("--step-scores", action="append", type=Path, default=[])
    parser.add_argument("--state", action="append", type=Path, default=[])
    parser.add_argument("--require-full-scores", action="store_true", help="Require both 1M score cases")
    args = parser.parse_args()
    if any(len(paths) > 1 for paths in (args.slot, args.step_scores, args.api)):
        parser.error("Supply each of --slot, --api and --step-scores at most once")
    if args.state and (len(args.state) != 1 or not args.step_scores):
        parser.error("Supply --state once, together with --step-scores FILE")
    if args.require_full_scores and not args.step_scores:
        parser.error("--require-full-scores requires --step-scores FILE")
    if not (
        args.native or args.vision or args.vision_native16 or args.slot or args.api or args.step_scores
    ):
        parser.error("supply --native DIR, --vision FILE, --slot FILE, --step-scores FILE or --api FILE")
    report = {}
    if args.native:
        report["native"] = [native(path) for path in args.native]
    if args.vision:
        report["vision"] = [vision(read(path)) for path in args.vision]
    if args.vision_native16:
        report["vision_native16"] = [
            vision(read(snapshot), native16=(direct, replay))
            for snapshot, direct, replay in args.vision_native16
        ]
    if args.slot:
        report["slot"] = slot(read(args.slot[0]))
    if args.api:
        report["api"] = api(read(args.api[0]))
    if args.step_scores:
        scores = read(args.step_scores[0])
        report["step_scores"] = step_scores(scores, require_full=args.require_full_scores)
        if args.state:
            report["state"] = state(read(args.state[0]), scores)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
