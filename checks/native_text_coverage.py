"""Validate a complete single-prompt set of native BF16 reduction witnesses.

python -m checks.native_text_coverage HF_CASE MERGED_CASE --replay isolated.json \
    --tree rms.json --attention attention.json --linear linear.json

Exit 0 means each recorded CUDA boundary is reproduced on its own inputs.
End-to-end agreement with the original HF output is reported separately.
Exit 1 leaves unexplained differences. Exit 2 rejects inconsistent evidence.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from checks import linear_schedule
from checks.compare_traces import (
    H,
    Engine,
    LAYERS,
    MEDIA,
    MODELING_SHA256,
    VOCAB,
    cast_bf16,
    check_media_rows,
    fields,
    require,
    sha,
    unique,
)


def graph(sp, image, video=False):
    """Independent expected operations and dependencies, in topological order."""
    inputs = ["input_ids"] + (["image"] if image else []) + (["video"] if video else [])
    yield "embed", "tree", "embedding_rms_merge", inputs
    prev = "embed"
    for i in range(LAYERS):
        p = f"layer.{i:02d}."
        local = i % 4 != 3
        rope = "_rope" if local else ""
        yield p + "pre", "tree", "centered_rms", [prev]
        for name in ("q", "k", "v", "gate"):
            yield p + name + "_raw", "linear", "linear", [p + "pre"]
        yield p + "q", "tree", "q_norm_scale" + rope, [p + "q_raw"]
        yield p + "k", "tree", "k_norm" + rope, [p + "k_raw"]
        yield p + "v", "pointwise", "copy", [p + "v_raw"]
        op = "sliding_attention" if local else "full_attention"
        yield p + "context", "attention", op, [p + x for x in "qkv"]
        yield p + "gated", "pointwise", "sigmoid_gate", [p + "context", p + "gate_raw"]
        yield p + "o_raw", "linear", "linear", [p + "gated"]
        yield p + "attn", "tree", "post_norm_add", [prev, p + "o_raw"]
        yield p + "mlp_pre", "tree", "centered_rms", [p + "attn"]
        for name in ("gate", "up"):
            yield p + name, "linear", "linear", [p + "mlp_pre"]
        yield p + "down_in", "pointwise", "silu_mul", [p + "gate", p + "up"]
        yield p + "down_raw", "linear", "linear", [p + "down_in"]
        yield p + "ffn", "tree", "post_norm_add", [p + "attn", p + "down_raw"]
        prev = p + "out"
        if sp and i:
            yield prev, "tree", "sp", [p + "ffn", f"directions[{i - 1}]"]
        else:
            yield prev, "pointwise", "copy", [p + "ffn"]
    yield "final", "tree", "rms", [prev]
    yield "raw_logits", "linear", "linear", ["final"]
    yield "logits", "pointwise", "softcap", ["raw_logits"]


def check_keys(rows, expected, context):
    missing = set(expected) ^ set(rows)
    require(not missing, f"Unexpected {context} fields: {sorted(missing)[:5]}")


def check_digest(value):
    require(
        isinstance(value, str) and len(value) == 64 and bytes.fromhex(value).hex() == value,
        "Invalid SHA-256 digest",
    )
    return value


def load(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=unique), sha(data)


def tensor(folder, m, key, shape):
    filename = key + ".bf16"
    require(m["shapes"][filename] == shape, f"Unexpected shape at {filename}")
    data = (folder / filename).read_bytes()
    digest = sha(data)
    if "sha256_tensors" in m:
        require(m["sha256_tensors"][filename] == digest, f"Digest mismatch in {folder}/{filename}")
    bits = np.frombuffer(data, "<u2").reshape(shape)
    require(not np.any((bits & 0x7F80) == 0x7F80), f"Non-finite BF16 in {filename}")
    return bits, digest


def media_evidence(folder, merged, baseline, reports):
    ids = merged["input_ids"]
    media = {kind: ids.count(token) for kind, token in MEDIA.items() if token in ids}
    for kind in MEDIA:
        key = "sha256_" + kind
        sources = [merged, baseline, reports["replay"], reports["linear"]]
        # Archived still-only norm reports predate the explicit feature
        # digest. Their mandatory parent-manifest hash remains checked.
        if "video" in media or key in reports["tree"]:
            sources.append(reports["tree"])
        if kind in media:
            _, digest = tensor(folder, merged, kind, [media[kind], 6656])
            require(all(source.get(key) == digest for source in sources), f"Different {kind} features")
        else:
            require(
                all(key not in source for source in sources) and not (folder / (kind + ".bf16")).exists(),
                f"Unexpected {kind} without placeholders",
            )
    return media


# A paired control is all-or-nothing, even for projections with zero changes.
CONTROL_COUNTS = (
    "full_bf16_native_different",
    "full_fp32_native_different",
    "control_fp32_native_different",
    "extra_control_products",
)
RANK_COUNTS = ("rank_bf16_native_different", "rank_bf16_vs_rounded_accumulator")
CONTROL_KEYS = {
    *CONTROL_COUNTS,
    *RANK_COUNTS,
    "fp32_control_tile",
    "sha256_full_bf16",
    "sha256_full_fp32_rounded",
    "sha256_control_fp32_rounded",
    "rank_bf16_sha256",
}
# Fixed before data validation. No selection based on observed error.
CONTROL_TILES = {(275, 4096, 6656): [64, 4096], (275, 6656, 19968): [128, 5120]}
WMMA_SHAPES = {(193, 6656, 4096), (193, 6656, 19968)}
METHOD_KEYS = {"fp32_control_method", "sha256_wmma_fp32"}


def count_field(n, limit, key):
    require(type(n) is int and 0 <= n <= limit, f"Invalid count at {key}")
    return n


def bf16_hex(bits):
    value = int(bits, 16)
    require(
        0 <= value < 2**32 and bits == f"{value:08x}" and (value & 0x7F800000) != 0x7F800000,
        "Invalid FP32 evidence",
    )
    return f"{(value + 0x7FFF + ((value >> 16) & 1)) >> 16:04x}"


def calibrated_methods(report):
    """Replay the candidate order using only the synthetic evidence."""
    data = report["fp32_calibration"]
    require(
        data["version"] == 2
        and data["seeds"] == list(linear_schedule.SEEDS)
        and data["environment"] == linear_schedule.environment(report),
        "Unexpected calibration policy or environment",
    )
    selected = {(VOCAB, H): "full"}
    for nk, row in zip(linear_schedule.PROJECTIONS, data["projections"], strict=True):
        require(row["shape"] == [report["tokens"], *nk], "Unexpected synthetic shape")
        method = row["method"]
        choices = linear_schedule.candidates(nk)
        require(method in choices, "Invalid calibrated control")
        pilot, holdout = row["pilot"], row["holdout"]
        require(pilot["native"] != holdout["native"], "Duplicate calibration trial")
        prefix = choices[: choices.index(method) + 1]
        for trial, expected in ((pilot, prefix), (holdout, (method,))):
            native = check_digest(trial["native"])
            require(trial["bf16"] == native, "Synthetic BF16 control differs")
            for attempt, name in zip(trial["attempts"], expected, strict=True):
                require(attempt["method"] == name, "Incorrect synthetic control order")
                exact = check_digest(attempt["sha256"]) == native
                require(exact == (name == method), "Expected first exact match and exact holdout")
        selected[nk] = method
    return selected


def paired_controls(key, w, shape, width, calibrated=None):
    """Validate both required controls. Preserve the original untiled comparison."""
    size = math.prod(shape)
    dims = shape[0], math.prod(shape[1:]), width
    expected = CONTROL_TILES.get(dims)
    # Archived reports had only the full and tiled controls. A new report
    # declares a single fixed method on every row, including unchanged rows.
    method = "tiled" if expected else "full"
    if calibrated is not None:
        method = calibrated[dims[1:]]
        expected = list(linear_schedule.TILES[dims[1:]]) if method == "tiled" else None
    elif "fp32_control_method" in w and dims in WMMA_SHAPES:
        method = "wmma_k16"
    if "fp32_control_method" in w or calibrated is not None:
        require(w.get("fp32_control_method") == method, f"Wrong FP32 control method at {key}")
    if method == "wmma_k16":
        check_digest(w.get("sha256_wmma_fp32"))
    else:
        require("sha256_wmma_fp32" not in w, f"Unexpected WMMA digest at {key}")
    require(w["fp32_control_tile"] == expected, f"Wrong control tile at {key}")
    original = w["sha256_native_bytes"]
    for field, digest in (
        ("full_bf16", "full_bf16"),
        ("full_fp32", "full_fp32_rounded"),
        ("control_fp32", "control_fp32_rounded"),
    ):
        count = count_field(w[field + "_native_different"], size, key)
        match = check_digest(w["sha256_" + digest]) == original
        require(match == (count == 0), f"Conflicting {field} digest at {key}")
    plain = w["full_fp32_native_different"]
    a, b = w["full_bf16_native_different"], w["control_fp32_native_different"]
    union = w["full_gemm_native_different"]
    require(max(a, b) <= union <= min(size, a + b), f"Wrong control union at {key}")
    if w["sha256_full_bf16"] == w["sha256_control_fp32_rounded"]:
        require(a == b == union, f"Inconsistent paired counts at {key}")
    if method == "full":
        require(
            plain == b and w["sha256_full_fp32_rounded"] == w["sha256_control_fp32_rounded"],
            f"Untiled FP32 output changed at {key}",
        )
    # Extra checks cover the set difference (plain != HF) minus (CUDA != HF).
    extra = count_field(w["extra_control_products"], width * size, key)
    changed = w["different"]
    require(
        extra % width == 0 and max(0, plain - changed) <= extra // width <= min(plain, size - changed),
        f"Impossible extra product coverage at {key}",
    )
    if w["sha256_full_fp32_rounded"] == w["sha256_merged_bytes"]:
        require(plain == changed and extra == 0, f"Repeated control products at {key}")
    if changed:
        if not a:
            require(w["full_bf16"] == w["native_bits"], f"Wrong BF16 control value at {key}")
        if not b:
            require(bf16_hex(w["control_fp32"]) == w["native_bits"], f"Wrong FP32 control value at {key}")
        if method == "full":
            require(w["control_fp32"] == w["full_fp32"], f"Changed FP32 sample at {key}")
    for field in (*RANK_COUNTS, "rank_bf16_sha256"):
        require(isinstance(w[field], list) and len(w[field]) == 2, f"Missing {field} at {key}")
    for rank, elements in enumerate(w["rank_elements"]):
        require(
            count_field(w["rank_bf16_native_different"][rank], elements, key) == 0,
            f"Rank BF16 control mismatch at {key}",
        )
        count_field(w["rank_bf16_vs_rounded_accumulator"][rank], elements, key)
        check_digest(w["rank_bf16_sha256"][rank])


def check_schedule(key, w, shape, width, tile, up_rows):
    """Reconstruct the expected rank-local packed matrix and dispatch path."""
    t = shape[0]
    suffix = key.split(".")[-1]
    parts = 4 if key == "raw_logits" else 1
    if parts == 4:
        weight, channels = "lm_head.weight", VOCAB // 8
    else:
        attention = suffix in {"q_raw", "k_raw", "v_raw", "gate_raw", "o_raw"}
        block = "self_attn" if attention else "mlp"
        stem = suffix.removesuffix("_raw")
        weight = f"model.language_model.layers.{int(key.split('.')[1])}.{block}.{stem}_proj.weight"
        channels = 6656 if w["split_k"] else 4352 if attention else 19968
    stripe = 0
    if w["split_k"] and tile and t >= 2 * tile:
        stripe = tile
    if suffix in ("gate", "up") and up_rows and t > up_rows:
        stripe = up_rows
    kernel = "narrow" if not stripe and t <= 16 else "cublasGemmEx"
    rank_width = width // 2 if w["split_k"] else width
    require(
        w["weight"] == weight
        and w["rank_shape"] == [t, channels, rank_width]
        and w["kernel"] == kernel
        and w["parts"] == parts
        and w["tile"] == stripe,
        f"Wrong projection layout or schedule at {key}",
    )


class LinearEvidence:
    """Check only the evidence actually captured. Never infer missing BF16 controls."""

    def __init__(self, report, merged, replay, args):
        self.report = report
        self.merged = merged
        rows = report["observations"]
        flags = [
            bool((CONTROL_KEYS | METHOD_KEYS | {"full_bf16", "control_fp32"}).intersection(w))
            for w in rows.values()
        ]
        self.paired = any(flags) or bool(
            {*CONTROL_COUNTS, *RANK_COUNTS, "native_workspace_bytes"} & report.keys()
        )
        if any(METHOD_KEYS.intersection(w) for w in rows.values()):
            require(
                all("fp32_control_method" in w for w in rows.values()),
                "Incomplete FP32 control methods",
            )
        if self.paired:
            require(
                all(flags) and all(CONTROL_KEYS <= w.keys() for w in rows.values()),
                "Incomplete paired linear controls",
            )
            require(
                type(report["native_workspace_bytes"]) is int and report["native_workspace_bytes"] >= 0,
                "Invalid native workspace size",
            )
        require(self.paired or not args.require_paired, "Paired BF16 and FP32 controls required")
        for key in (
            "raw",
            "mode",
            "logits_rows",
            "first_logit_position",
            "sha256_image",
            "sha256_video",
            "sha256_directions",
        ):
            require(report.get(key) == merged.get(key), f"Different linear {key}")
        native_hashes = sum("sha256_native_bytes" in replay["observations"][key] for key in rows)
        require(report["native_hashes"] == native_hashes, "Incorrect native linear digest coverage")
        self.tile = report.get("tile", 0)
        self.up_rows = report.get("up_rows", 0)
        require(
            type(self.tile) is int
            and self.tile in (0, 1024, 2048, 4096)
            and type(self.up_rows) is int
            and self.up_rows >= 0,
            "Invalid engine tile configuration",
        )
        if self.paired or {"tile", "up_rows", "dynamic_libraries"} & report.keys():
            require({"tile", "up_rows", "dynamic_libraries"} <= report.keys(), "Incomplete GEMM provenance")
        libraries = report.get("dynamic_libraries", {})
        require(isinstance(libraries, dict), "Invalid cuBLAS provenance")
        self.libraries_rechecked = args.blas_dir is not None
        self.providers = {}
        if libraries or args.blas_dir:
            check_keys(libraries, ("libcublas.so.13", "libcublasLt.so.13"), "cuBLAS")
            for name, record in libraries.items():
                digest = check_digest(record["sha256"])
                require(Path(record["path"]).name.startswith(name), f"Unexpected library for {name}")
                if args.blas_dir:
                    # Only read the directory explicitly provided on the command line.
                    with (args.blas_dir / name).open("rb") as f:
                        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"Wrong {name}")
                self.providers[name] = digest
        self.calibrated = None
        if "fp32_calibration" in report:
            require(
                self.paired
                and all("fp32_control_method" in w for w in rows.values())
                and native_hashes == len(rows),
                "Incomplete calibrated controls",
            )
            self.calibrated = calibrated_methods(report)
        elif getattr(args, "require_calibrated", False):
            raise ValueError("Missing FP32 calibration")
        self.engine = Engine(args.cuda) if args.cuda else None
        if self.engine:
            require(
                self.engine.ids == merged["input_ids"]
                and all(merged[k] == v for k, v in self.engine.info.items()),
                "Different raw CUDA case",
            )
        self.sources = set()

    def raw_ranks(self, field, w, shape, width):
        t = shape[0]
        source = w["source"] + ".bf16"
        if source not in self.sources:
            xs = self.engine.ranks(source, [t, width // 2 if w["split_k"] else width])
            if w["split_k"]:
                xs = [np.concatenate(xs, axis=1)]
            for x in xs:
                require(
                    sha((x >> 16).astype("<u2")) == self.merged["sha256_tensors"][source],
                    f"Different raw linear operand {source}",
                )
            self.sources.add(source)
        ranks = self.engine.ranks(field.source, field.shape(t, local=True))
        require([sha(x) for x in ranks] == w["rank_sha256"], f"Different raw ranks at {field.name}")
        if w["split_k"]:
            joined = np.add(ranks[0].view("<f4"), ranks[1].view("<f4"), dtype="<f4").view("<u4")
        else:
            joined = np.concatenate(ranks, axis=1)
        require(
            sha((cast_bf16(joined) >> 16).astype("<u2")) == w["sha256_merged_bytes"],
            f"Wrong rank reconstruction at {field.name}",
        )
        if w["different"]:
            require(
                f"{int(joined[tuple(w['first_index'])]):08x}" == w["joined_fp32"],
                f"Wrong joined accumulator at {field.name}",
            )
        return ranks

    def check(self, field, row, recorded, shape, width):
        key = field.name
        w = self.report["observations"][key]
        check_schedule(key, w, shape, width, self.tile, self.up_rows)
        if row["different"]:
            require(
                w["different_rows"] == row["different_rows"]
                and w["max_abs"] == row["max_abs"]
                and bf16_hex(w["joined_fp32"]) == row["recorded_bits"],
                f"Wrong GEMM sample at {key}",
            )
            plain = w.get("full_fp32_native_different", w["full_gemm_native_different"])
            sample = bf16_hex(w["full_fp32"])
            if not plain:
                require(sample == row["native_bits"], f"Wrong unsplit sample at {key}")
        ranks = self.raw_ranks(field, w, shape, width) if self.engine else None
        if self.paired:
            paired_controls(key, w, shape, width, self.calibrated)
            if not w["split_k"]:
                rounded = [np.ascontiguousarray(x) for x in np.split(recorded, 2, axis=1)]
            elif ranks is not None:
                rounded = [(cast_bf16(x) >> 16).astype("<u2") for x in ranks]
            else:
                return
            for i, x in enumerate(rounded):
                matched = sha(x) == w["rank_bf16_sha256"][i]
                require(
                    matched == (w["rank_bf16_vs_rounded_accumulator"][i] == 0),
                    f"Conflicting rank BF16 digest at {key}",
                )

    def summary(self):
        rows = self.report["observations"].values()
        if self.engine:
            require(len(self.sources) == 4 * LAYERS + 1, "Incomplete raw operand coverage")
        totals = dict(
            fp32_rank_elements=sum(sum(w["rank_elements"]) for w in rows),
            changed_tensors=sum(bool(w["different"]) for w in rows),
            checked_products=sum(w["checked_products"] for w in rows),
            full_gemm_native_different=sum(w["full_gemm_native_different"] for w in rows),
        )
        if self.paired:
            totals.update({key: sum(w[key] for w in rows) for key in CONTROL_COUNTS})
            totals.update({key: sum(sum(w[key]) for w in rows) for key in RANK_COUNTS})
        for key, number in totals.items():
            require(
                type(self.report[key]) is int and self.report[key] == number, f"Wrong linear {key} total"
            )
        return dict(
            controls="paired_bf16_fp32" if self.paired else "fp32_only",
            cublas=self.report["cublas"],
            dynamic_libraries=self.providers,
            libraries_rechecked=self.libraries_rechecked,
            raw_ranks_rechecked=bool(self.engine),
            raw_sources_rechecked=len(self.sources),
            rank_files=self.report["fp32_rank_files"],
            native_hashes=self.report["native_hashes"],
            synthetic_calibration=self.calibrated is not None,
            tiled_fp32_controls=sum(bool(w.get("fp32_control_tile")) for w in rows),
            wmma_fp32_controls=sum(w.get("fp32_control_method") == "wmma_k16" for w in rows),
            **totals,
        )


def check_witness(key, family, row, evidence, merged_hash, shape, width):
    """Return the native digest and residual count after the intervention."""
    count = row["different"]
    if "sha256_native_bytes" in row:
        check_digest(row["sha256_native_bytes"])
    if family == "pointwise":
        digest = row.get("sha256_native_bytes", merged_hash if not count else None)
        require((digest == merged_hash) == (count == 0), f"Conflicting pointwise result at {key}")
        return digest, count

    witness = evidence[family]["observations"][key]
    for field in ("different", "elements"):
        require(row[field] == witness[field], f"Different replay {field} at {key}")
    original = check_digest(witness["sha256_native_bytes"])
    require((original == merged_hash) == (count == 0), f"Conflicting native result at {key}")
    if "sha256_native_bytes" in row:
        require(original == row["sha256_native_bytes"], f"Unpaired native output at {key}")
    if count:
        first = witness["first_native"] if family == "tree" else witness
        position = first["index"] if family == "tree" else first["first_index"]
        require(
            position == row["first_index"]
            and first["native_bits"] == row["native_bits"]
            and first["recorded_bits"] == row["recorded_bits"],
            f"Different first error at {key}",
        )

    if family == "linear":
        require(
            witness["sha256_merged_bytes"] == merged_hash and witness["shape"] == shape,
            f"Wrong projection output for {key}",
        )
        require(
            witness["source"] == row["inputs"][0]
            and type(witness["checked_products"]) is int
            and witness["checked_products"] == width * count,
            f"Unchecked dot products at {key}",
        )
        split_k = key.endswith((".o_raw", ".down_raw"))
        per_rank = math.prod(shape) if split_k else math.prod(shape) // 2
        require(
            witness["split_k"] is split_k
            and witness["rank_elements"] == [per_rank, per_rank]
            and len(witness["rank_sha256"]) == 2,
            f"Missing or incomplete rank at {key}",
        )
        for digest in witness["rank_sha256"]:
            check_digest(digest)
        return original, witness["full_gemm_native_different"]

    residual = witness["unexplained"]
    exact = check_digest(witness["sha256_tree_bytes"]) == merged_hash
    require(witness["exact"] is exact and exact == (residual == 0), f"Conflicting witness at {key}")
    if family == "attention":
        require(
            witness["sha256_input_file"] == merged_hash and witness["operation"] == row["operation"],
            f"Wrong attention inputs at {key}",
        )
        if exact:
            require(
                sum(witness["attributed"].values()) == count, f"Incomplete attention attribution at {key}"
            )
    else:
        group = "sp" if row["operation"] == "sp" else "qk" if key.endswith((".q", ".k")) else "rms"
        method = {"rms": "512x13", "qk": "64x2", "sp": "512xfma"}[group]
        require(
            witness["operation"] == group
            and witness["method"] == method
            and 0 <= witness["newly_different"] <= residual,
            f"Invalid reduction at {key}",
        )
    return original, residual


def check_summaries(evidence, partitions, length):
    replay, tree = evidence["replay"], evidence["tree"]
    attention, linear = evidence["attention"], evidence["linear"]
    for report in (replay, tree):
        totals = {}
        for item in report["observations"].values():
            group = totals.setdefault(item["operation"], Counter())
            group.update(tensors=1, elements=item["elements"], different=item["different"])
            if report is replay:
                group.update(changed_tensors=int(bool(item["different"])))
            else:
                group.update(unexplained=item["unexplained"])
        check_keys(report["groups"], totals, "operation summary")
        for op, group in totals.items():
            require(all(report["groups"][op][k] == v for k, v in group.items()), f"Wrong {op} totals")
    changed = [key for key, value in replay["observations"].items() if value["different"]]
    require(
        replay["tensors"] == len(replay["observations"])
        and replay["changed_tensors"] == len(changed)
        and replay["first_difference"] == next(iter(changed), None),
        "Wrong replay summary",
    )
    for group, report in (("linear", linear), ("attention", attention)):
        for key in ("elements", "different"):
            require(report[key] == partitions[group][key], f"Wrong {group} {key}")
    require(
        linear["tensors"] == partitions["linear"]["tensors"]
        and linear["fp32_rank_files"] == 2 * linear["tensors"]
        and linear["full_gemm_native_different"] == partitions["linear"]["unexplained"]
        and linear["checked_products"]
        == sum(row["checked_products"] for row in linear["observations"].values()),
        "Incomplete linear coverage",
    )
    require(
        attention["layers"] == LAYERS
        and attention["native_softmax_fp32_exact"] is True
        and attention["unexplained"] == partitions["attention"]["unexplained"],
        "Incomplete attention coverage",
    )
    for op in ("sliding_attention", "full_attention"):
        mask = attention["masks"][op]
        window = 2048 if op == "sliding_attention" else length
        pairs = sum(min(j + 1, window) for j in range(length))
        require(
            mask["visible_pairs"] == pairs
            and mask["masked_pairs"] == length**2 - pairs
            and mask["rows_excluding_past"] == max(0, length - window),
            f"Inconsistent {op} mask",
        )
    require(tree["exact"] is (not partitions["tree"]["unexplained"]), "Tree summary mismatch")
    require(
        linear["status"] == ("unresolved" if partitions["linear"]["unexplained"] else "witnessed"),
        "Linear summary mismatch",
    )
    require(
        attention["status"] == ("unexplained" if attention["unexplained"] else "reproduced"),
        "Attention summary mismatch",
    )


def run(args):
    n, native_hash = load(args.native / "manifest.json")
    m, merged_hash = load(args.merged / "manifest.json")
    evidence, hashes = {}, dict(native_manifest=native_hash, merged_manifest=merged_hash)
    for family in ("replay", "tree", "attention", "linear"):
        evidence[family], hashes[family] = load(getattr(args, family))
    replay = evidence["replay"]
    ids = m["input_ids"]
    scale = float(np.float32(m["sp"]))
    length, tail = len(ids), m["logits_rows"]
    require(0 <= scale <= 2 and length == m["tokens"] and 1 <= tail <= length, "Invalid shape or SP scale")
    require(all(type(i) is int and 0 <= i < VOCAB for i in ids), "Invalid token ID")
    require(
        n["input_ids"] == ids
        and n["packed_lengths"] == [length]
        and n["replay_sha256"] is None
        and n["layer"] is None,
        "Need a standalone native baseline",
    )
    require(sha(np.asarray(ids, dtype="<i4").tobytes()) == m["sha256_prompt"], "Wrong token digest")
    require(
        n["implementation"] == "eager"
        and n["transformers"] == "5.19.0"
        and n["sha256_modeling"] == MODELING_SHA256
        and n["device"].startswith("cuda")
        and n["float32_matmul_precision"] == "highest"
        and n["allow_bf16_reduced_precision_reduction"] is False,
        "Unexpected native precision policy",
    )
    for key in ("sha256_prompt", "sha256_directions", "logits_rows"):
        require(n.get(key) == m.get(key) == replay.get(key), f"Different {key}")
    require(float(np.float32(n["sp"])) == scale and replay["tokens"] == length, "Different replay case")
    if scale:
        check_digest(m["sha256_directions"])
    for family, report in evidence.items():
        require(report["sha256_manifest"] == merged_hash, f"{family} belongs to another capture")
        if family != "replay":
            require(report["sha256_replay"] == hashes["replay"], f"{family} belongs to another replay")
        for key in ("sha256_prompt", "sha256_config", "sha256_index", "device", "torch"):
            require(report[key] == n[key], f"Different {key} in {family}")
        require(
            float(np.float32(report["sp"])) == scale and report["tokens"] == length,
            f"Different SP or prompt length in {family}",
        )
        if family != "linear":
            for key in (
                "implementation",
                "transformers",
                "sha256_modeling",
                "float32_matmul_precision",
                "allow_bf16_reduced_precision_reduction",
            ):
                require(report[key] == n[key], f"Different {key} in {family}")

    media = media_evidence(args.merged, m, n, evidence)
    plan = list(graph(scale, "image" in media, "video" in media))
    layout = {field.name: field for field in fields(scale)}
    names = set(layout)
    require(len(names) == len(plan) == 992, "Incomplete graph")
    check_keys(names, [key for key, *_ in plan], "graph")
    filenames = {field.native for field in layout.values()}
    all_files = filenames | {kind + ".bf16" for kind in media}
    check_keys(n["shapes"], filenames, "native")
    check_keys(m["shapes"], all_files, "merged")
    check_keys(m["sha256_tensors"], all_files, "merged digest")
    check_keys(m["derived"], {field.native for field in layout.values() if field.accumulator}, "derived")
    for family, report in evidence.items():
        selected = names if family == "replay" else {key for key, part, *_ in plan if part == family}
        check_keys(report["observations"], selected, family)
    if "sha256_tensors" in n:
        check_keys(n["sha256_tensors"], filenames, "native digest")
    rows = replay["observations"]
    bound = sum("sha256_native_bytes" in row for row in rows.values())
    require(bound in (0, len(names)), "Partial native hash set")
    strict = bound == len(names) and "sha256_tensors" in n
    require(strict or args.legacy_summary, "Missing native digests. Regenerate native and same-input runs")
    linear = LinearEvidence(evidence["linear"], m, replay, args)

    partitions = {part: Counter() for part in ("tree", "attention", "linear", "pointwise")}
    direct = Counter()
    changed = set()
    unresolved = {}
    first = None
    for key, part, op, inputs in plan:
        row, field = rows[key], layout[key]
        require(
            row["operation"] == op
            and row["inputs"] == inputs
            and row["includes_reduction"] is (part != "pointwise")
            and row["derived"] is bool(field.accumulator),
            f"Different operation or inputs for {key}",
        )
        if field.accumulator:
            info = m["derived"][field.native]
            require(
                info["derived"] is True
                and info["source"] == field.source
                and info["layout"] == field.layout,
                f"Different accumulator or tensor-parallel layout at {key}",
            )
        shape = field.shape(tail if key in ("final", "raw_logits", "logits") else length)
        baseline, baseline_hash = tensor(args.native, n, key, shape)
        recorded, recorded_hash = tensor(args.merged, m, key, shape)
        if key == "embed" and media:
            check_media_rows(ids, baseline, n)
            check_media_rows(ids, recorded, m)
        require(row["sha256_input_file"] == recorded_hash, f"Different replay input for {key}")
        elements = math.prod(shape)
        count = row["different"]
        require(
            row["elements"] == elements and type(count) is int and 0 <= count <= elements,
            f"Wrong local counts for {key}",
        )
        if count:
            index = tuple(row["first_index"])
            require(
                len(index) == len(shape)
                and all(0 <= a < b for a, b in zip(index, shape))
                and row["recorded_bits"] == f"{recorded[index]:04x}",
                f"Wrong first mismatch at {key}",
            )
        width = math.prod(m["shapes"][inputs[0] + ".bf16"][1:]) if part == "linear" else 0
        local_hash, remaining = check_witness(key, part, row, evidence, recorded_hash, shape, width)
        if part == "linear":
            linear.check(field, row, recorded, shape, width)
        require(type(remaining) is int and 0 <= remaining <= elements, f"Invalid residual at {key}")
        if remaining:
            unresolved[key] = remaining
        partitions[part].update(tensors=1, elements=elements, different=count, unexplained=remaining)
        # Where the two natural passes reach identical inputs, the unmodified
        # native output must also be identical to the native same-input result.
        if not changed.intersection(inputs) and local_hash:
            require(local_hash == baseline_hash, f"Same inputs, inconsistent native output at {key}")
        delta = int(np.count_nonzero(baseline != recorded))
        if delta:
            changed.add(key)
            first = first or key
        direct.update(tensors=1, elements=elements, different=delta, changed_tensors=int(bool(delta)))
        if key == "logits":
            logits = dict(elements=elements, different=delta, rows=tail, vocabulary=shape[1])

    same = Counter()
    for values in partitions.values():
        same.update(values)
    require(same["tensors"] == 992 and same["elements"] == direct["elements"], "Incomplete coverage")
    check_summaries(evidence, partitions, length)
    require(
        set(replay["pointwise_mismatches"])
        == {k for k, part, *_ in plan if part == "pointwise" and k in unresolved},
        "Pointwise summary mismatch",
    )
    return dict(
        status="unresolved" if unresolved else "reproduced",
        binding="native_digest" if strict else "legacy_summary",
        linear_evidence=linear.summary(),
        media={kind: dict(rows=count, sha256=m["sha256_" + kind]) for kind, count in media.items()},
        sha256=hashes,
        sha256_prompt=m["sha256_prompt"],
        tokens=length,
        sp=scale,
        end_to_end=dict(**direct, bit_exact=not changed, first_difference=first, logits=logits),
        same_inputs=dict(**same, partitions=partitions, unresolved=unresolved),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("merged", type=Path)
    for key in ("replay", "tree", "attention", "linear"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--legacy-summary", action="store_true", help="accept older traces without native hashes"
    )
    parser.add_argument(
        "--require-paired", action="store_true", help="require both BF16 and FP32 GEMM controls"
    )
    parser.add_argument(
        "--require-calibrated", action="store_true", help="require synthetic FP32 calibration"
    )
    parser.add_argument(
        "--cuda", type=Path, help="recheck rank inputs and FP32 accumulators from this raw case"
    )
    parser.add_argument(
        "--blas-dir", type=Path, help="rehash both cuBLAS providers in this explicit directory"
    )
    try:
        report = run(parser.parse_args())
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        print(json.dumps(dict(status="invalid", error=str(exc))))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "reproduced")


if __name__ == "__main__":
    sys.exit(main())
