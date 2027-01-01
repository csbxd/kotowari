import random

import numpy as np
from tokenizers import Tokenizer

from checks.paths import TOKENIZER

tok = Tokenizer.from_file(TOKENIZER)


def ids(s):
    return tok.encode(s, add_special_tokens=False).ids


random.seed(393)
block = ids(
    "".join(
        "Log entry %d: module %s finished with status %d in %d ms.\n"
        % (
            i,
            random.choice(["alpha", "beta", "delta", "gamma", "omega", "sigma"]),
            random.choice([200, 201, 204]),
            random.randrange(10000),
        )
        for i in range(9600)
    )
)
# The 40-token case leaves exactly the step-by-step diagnostic budget.
# Keep the 128-token case last, so the full-prefill suffix extends that case.
for n in [100000, 1048576 - 40, 1048576 - 128]:
    x = tok.encode(
        "Archive search and Python programming task. Three important records give the unique project access codes for Orion, Vega and Lyra. Remember all three exactly.\nBEGIN ARCHIVE\n"
    ).ids

    def pad(p):
        assert len(x) <= p
        x.extend((block * (1 + (p - len(x)) // len(block)))[: p - len(x)])

    for off, key, val in [
        (256, "Orion", "PINE-7429"),
        (n // 2, "Vega", "LIME-5631"),
        (n - 1024, "Lyra", "RUBY-2087"),
    ]:
        pad(off)
        x.extend(
            ids(
                f"\n\n*** IMPORTANT RECORD ***\nThe unique project access code for {key} is {val}.\n*** END OF IMPORTANT RECORD ***\n\n"
            )
        )
        print(n, off, key, val)
    tail = ids(
        '\nEND ARCHIVE\n\nQuestion: What are the three unique project access codes for Orion, Vega and Lyra? Use the important records in the archive. Write a Python function named project_codes() returning a dictionary mapping each project name to its exact code.\nAnswer: Here is the Python function with all three access codes from the archive:\n\n```python\ndef project_codes():\n    return {\n        "Orion": "'
    )
    pad(n - len(tail))
    x.extend(tail)
    assert len(x) == n
    np.array(x, dtype="<i4").tofile(f"tests/{n}.bin")
    if n == 100000:
        np.array(x[:2049], dtype="<i4").tofile("tests/boundary.bin")
        # First 256-query sliding block with 2047 past keys and a real
        # extra masked column. The shorter boundary case cannot enter it.
        np.array(x[:2305], dtype="<i4").tofile("tests/aligned.bin")
# The extra 128 genuine prompt tokens are for the full-prefill branch
# only, with no retrieval answer in the suffix.
extra = ids(
    ("Read the archive carefully and verify the records before forming the final dictionary.\n") * 32
)[:128]
np.array(x + extra, dtype="<i4").tofile("tests/1048576.bin")
