"""Compare raw worker captures, including the transition to physical BF16 storage."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare_traces import Engine, require


def compare(left: Path, right: Path):
    a, b = Engine(left), Engine(right)
    require(a.ids == b.ids and a.info == b.info, "capture parameters or inputs differ")
    require(len(a.fields) == len(b.fields) == 992, "incomplete trace")
    elements = changed = tensors = 0
    for old, new in zip(a.fields, b.fields, strict=True):
        require(old.name == new.name and old.layout == new.layout and old.dims == new.dims, "layout drift")
        shape = old.shape(a.length(old), local=True)
        # Engine.ranks widens BF16 by padding low bits only. It never narrows an
        # FP32 accumulator. Compare both replicas even for non-sharded outputs.
        for rank, (x, y) in enumerate(
            zip(a.ranks(old.source, shape), b.ranks(new.source, shape), strict=True)
        ):
            if not np.array_equal(x, y):
                offset = int(np.argmax(x.ravel() != y.ravel()))
                raise ValueError(f"{old.name}: rank {rank}, differing bit pattern at element {offset}")
            elements += x.size
            changed += int(old.widened != new.widened)
            tensors += 1
    return dict(**a.info, bit_exact=True, rank_tensors=tensors, elements=elements, changed_storage=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right), allow_nan=False))
