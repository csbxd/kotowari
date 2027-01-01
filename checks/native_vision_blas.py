"""Record loaded NVIDIA libraries and probe FC2 bias rounding on native operands."""

import argparse
import base64
import ctypes
import json
import os
from importlib.metadata import distribution
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from checks.native_vision import digest
from checks.paths import MODEL

BLAS_VERSION = "13.4.3.11"


class DlInfo(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("address", ctypes.c_void_p),
    ]


def libraries():
    package = distribution("nvidia-cublas")
    records = {p.name: p for p in package.files}
    result = {}
    for filename, symbol in (
        ("libcublas.so.13", "cublasGetVersion_v2"),
        ("libcublasLt.so.13", "cublasLtGetVersion"),
    ):
        # Inspect symbols already loaded by PyTorch. Do not change dispatch.
        lib = ctypes.CDLL(filename, mode=os.RTLD_NOLOAD)
        info = DlInfo()
        if not ctypes.CDLL(None).dladdr(getattr(lib, symbol), ctypes.byref(info)):
            raise RuntimeError(f"cannot locate loaded {filename}")
        path = Path(info.path.decode()).resolve()
        sha = digest(path)
        source = records[filename]
        verified = (
            source.hash.mode == "sha256"
            and source.size == path.stat().st_size
            and source.hash.value == base64.urlsafe_b64encode(bytes.fromhex(sha)).decode().rstrip("=")
        )
        result[filename] = {"path": str(path), "sha256": sha, "matches_record": verified}
    return {"package_version": package.version, "loaded": result}


def require_native_blas(info):
    if info["package_version"] != BLAS_VERSION or not all(
        item["matches_record"] for item in info["loaded"].values()
    ):
        raise ValueError(f"expected loaded NVIDIA libraries from nvidia-cublas=={BLAS_VERSION}")


@torch.inference_mode()
def probe(folder, root, device):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest.get("replay_sha256") is not None or manifest["preprocess_only"]:
        raise ValueError("provide a full, unmodified HF vision trace")
    index = root / "model.safetensors.index.json"
    if digest(index) != manifest["checkpoint_sha256"][index.name]:
        raise ValueError("checkpoint differs from trace")
    files = json.loads(index.read_bytes())["weight_map"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cases = {n: {"different": 0, "layers_equal": 0} for n in range(4, 73, 4)}
    for i in range(50):
        name = f"layer.{i}.gelu.bf16"
        rows, width = manifest["shapes"][name]
        if rows < max(cases) or width != 8960:
            raise ValueError("need 72 or more HF patch rows")
        x = torch.from_file(str(folder / name), dtype=torch.bfloat16, size=rows * width)
        x = x.view(rows, width)[: max(cases)].to(device)
        params = []
        for suffix in ("weight", "bias"):
            key = f"model.vision_tower.layers.{i}.mlp.fc2.{suffix}"
            with safe_open(root / files[key], framework="pt") as shard:
                params.append(shard.get_tensor(key).to(device))
        weight, bias = params
        zero = torch.zeros_like(bias)
        for n, item in cases.items():
            native = F.linear(x[:n], weight, bias)
            # Keep the zero bias so both calls dispatch the biased addmm.
            before = F.linear(x[:n], weight, zero)
            candidate = before + bias
            mismatch = (native.view(torch.int16) != candidate.view(torch.int16)).sum().item()
            item["different"] += mismatch
            item["layers_equal"] += int(mismatch == 0)
    return {
        "trace_sha256": digest(folder / "manifest.json"),
        "torch": str(torch.__version__),
        **libraries(),
        "fc2_bf16_before_bias": cases,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = probe(args.trace, args.model, args.device)
    print(json.dumps(result, indent=2))
    require_native_blas(result)


if __name__ == "__main__":
    main()
