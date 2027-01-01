import numpy as np
from tokenizers import Tokenizer

from checks.paths import TOKENIZER

tok = Tokenizer.from_file(TOKENIZER)
prompts = dict(
    code='def fibonacci(n: int) -> int:\n    """Return the nth Fibonacci number."""\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n',
    reason="If a train travels 180 km in 3 hours and then 120 km in 2 hours, its average speed is the total distance divided by the total time: 300 / 5 = 60 km/h.",
    zh="春天来了，公园里的樱花开了。小明买了三本书，每本十二元，又买了一支五元的笔。他一共花了四十一元。",
    short='def binary_search(arr, target):\n    """Return the index of target in sorted arr, or -1 if missing."""\n',
)
for name, v in prompts.items():
    x = tok.encode(v).ids
    print(name, len(x))
    np.array(x, dtype="i").tofile(f"tests/{name}.bin")
    if name == "code":
        np.array(x[:8], dtype="<i4").tofile("tests/narrow.bin")
