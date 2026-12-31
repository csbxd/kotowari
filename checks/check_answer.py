"""Check every generated image-answer token against the independent dense oracle."""

import json

import numpy as np
from tokenizers import Tokenizer

from kotowari.paths import TOKENIZER

tok = Tokenizer.from_file(TOKENIZER)
base = len(np.fromfile("tests/visual.bin", "<i4"))
sequence = np.fromfile("tests/visual-answer.bin", "<i4")[base:]
ref = np.memmap("tests/visual-answer.torch", dtype="<f4", mode="r").reshape(-1, 202048)[base - 1 : -1]
pred = ref.argmax(1)
assert len(pred) == len(sequence)


# Only compare the public answer and aggregate counters, never dump reasoning.
def answer(ids):
    text = tok.decode(ids.tolist(), skip_special_tokens=False)
    return text.split(" to=user<|message|>")[-1].split("<|eot|>")[0].strip()


print(
    json.dumps(
        {
            "tokens": len(pred),
            "argmax_same": int((sequence == pred).sum()),
            "first_difference": np.flatnonzero(sequence != pred).tolist()[:1],
            "engine_correct": answer(sequence) == "7429",
            "reference_correct": answer(pred) == "7429",
            "same_answer": answer(sequence) == answer(pred),
        }
    )
)
