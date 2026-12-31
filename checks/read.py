import sys

from tokenizers import Tokenizer

from kotowari.paths import TOKENIZER

t = Tokenizer.from_file(TOKENIZER)
for f in sys.argv[1:]:
    ids = []
    for l in open(f):
        if l.startswith("id "):
            ids.append(int(l[3:]))
        elif ids:
            print(f, len(ids), repr(t.decode(ids, skip_special_tokens=False)))
            ids = []
    if ids:
        print(f, len(ids), repr(t.decode(ids, skip_special_tokens=False)))
