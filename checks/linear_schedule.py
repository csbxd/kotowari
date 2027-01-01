"""Ordered, length-independent FP32 controls for synthetic calibration."""

import json
from math import prod

from checks.compare_traces import FFN, H, KV, Q, require, sha

SEEDS = (42, 393)
PROJECTIONS = ((prod(Q), H), (prod(KV), H), (H, prod(Q)), (FFN, H), (H, FFN))
TILES = {(prod(Q), H): (64, prod(Q)), (H, FFN): (128, 5120)}


def candidates(nk):
    require(nk in PROJECTIONS, "Unknown projection for calibration")
    return ("full", "wmma_k16", "tiled") if nk in TILES else ("full", "wmma_k16")


def environment(report):
    providers = report["dynamic_libraries"]
    require(set(providers) == {"libcublas.so.13", "libcublasLt.so.13"}, "Need both cuBLAS providers")
    values = [report[k] for k in ("device", "torch", "cublas", "native_workspace_bytes")]
    values += [providers[k]["sha256"] for k in sorted(providers)]
    return sha(json.dumps(values, separators=(",", ":")).encode())
