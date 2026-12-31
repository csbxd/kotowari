import json
import sys

import numpy as np


def load(path):
    return np.fromfile(path, dtype="<f4").reshape(-1, 202048).astype("d")


def nll(x, ids):
    x = x[:-1]
    return (np.logaddexp.reduce(x, axis=1) - x[np.arange(len(x)), ids[1:]]).mean()


for name in ["code", "reason", "zh"]:
    p = "tests/" + name + "."
    ids = np.fromfile(p + "bin", dtype="<i4")
    a = load(p + (sys.argv[2] if len(sys.argv) > 2 else "out"))
    b = load(p + sys.argv[1])
    assert np.isfinite(a).all() and np.isfinite(b).all() and a.shape == b.shape
    c = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    na, nb = nll(a, ids), nll(b, ids)
    print(
        json.dumps(
            dict(
                sample=name,
                n=len(ids) - 1,
                engine_nll=na,
                baseline_nll=nb,
                d_nll=na - nb,
                engine_ppl=np.exp(na),
                baseline_ppl=np.exp(nb),
                d_ppl=np.exp(na) - np.exp(nb),
                cosine=c.mean(),
                worst_cosine=c.min(),
                max_abs=np.max(np.abs(a - b)),
                rmse=np.sqrt(((a - b) ** 2).mean()),
                bit_equal=bool(np.array_equal(a.view("u8"), b.view("u8"))),
                argmax_same=int((a.argmax(1) == b.argmax(1)).sum()),
                positions=len(a),
            )
        )
    )
