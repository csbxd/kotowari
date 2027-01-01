import sys

from tokenizers import Tokenizer

from checks.paths import TOKENIZER

t = Tokenizer.from_file(TOKENIZER)
for f in sys.argv[1:]:
    ids = []
    for line in open(f):
        if line.startswith("id "):
            ids.append(int(line[3:]))
        elif ids:
            print(f, len(ids), repr(t.decode(ids, skip_special_tokens=False)))
            ids = []
    if ids:
        print(f, len(ids), repr(t.decode(ids, skip_special_tokens=False)))
