"""Compare recorded kotowari validation logits, checking archived NLLs first."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from kotowari.paths import TOKENIZER

tok = Tokenizer.from_file(TOKENIZER)
checks = {}
for label in ("base", "sp"):
    lines = Path(f"validation/{label}.jsonl").read_text().splitlines()
    checks[label] = {z["sample"]: z["engine_nll"] for z in map(json.loads, lines)}

report = {"source": "archived BF16 TP2 validation, no new GPU execution", "samples": []}
for name in ("code", "zh", "reason"):
    ids = np.fromfile(f"tests/{name}.bin", "<i4")
    files = [Path(f"tests/{name}.{ext}") for ext in ("out", "sp.out")]
    a, b = [np.fromfile(p, "<f4").reshape(len(ids), 202048) for p in files]
    for x, label in [(a, "base"), (b, "sp")]:
        assert np.isfinite(x).all()
        y = x[:-1].astype("d")
        nll = (np.logaddexp.reduce(y, axis=1) - y[np.arange(len(ids) - 1), ids[1:]]).mean()
        assert abs(nll - checks[label][name]) < 1e-9
        del y
    i, j = a.argmax(-1), b.argmax(-1)
    changes = []
    for row in np.flatnonzero(i != j):
        t = [int(i[row]), int(j[row])]
        changes.append(
            dict(
                prefix_tokens=int(row + 1),
                ids=t,
                text=[tok.decode([k]) for k in t],
                base=a[row, t].tolist(),
                sp=b[row, t].tolist(),
            )
        )
    report["samples"].append(
        dict(
            fixture=name,
            positions=len(a),
            changed_rows=int((a != b).any(axis=1).sum()),
            changed_argmax=len(changes),
            examples=changes,
            sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        )
    )
print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
