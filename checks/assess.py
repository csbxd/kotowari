"""Verify the needle responses and telemetry, never executing model output."""

import ast
import json
import re
import statistics
import sys
from pathlib import Path

from tokenizers import Tokenizer

from kotowari.paths import TOKENIZER

root = Path(sys.argv[1])
tok = Tokenizer.from_file(TOKENIZER)
assert (root / "rc").read_text().strip() == "0"
assert "full_prefill" in (root / "run.log").read_text()
assert (root / "ids").read_text().rstrip().endswith("done")
log = (root / "run.log").read_text()
groups = []
rows = []
for line in (root / "ids").read_text().splitlines():
    if line.startswith("id "):
        rows.append(int(line[3:]))
    elif rows:
        groups.append(rows)
        rows = []
assert len(groups) in (6, 11, 12)
assert all(g == groups[4] for g in groups[5:])
variants = len(groups) - 6
groups = groups[:6]
assert groups[::2] == groups[1::2]
assert [len(g) for g in groups[::2]] == [80, 64, 128]
expected = dict(Orion="PINE-7429", Vega="LIME-5631", Lyra="RUBY-2087")
reports = []
for i in (2, 4):
    reply = tok.decode(groups[i], skip_special_tokens=False)
    source = 'def project_codes():\n    return {\n        "Orion": "' + reply.split("```", 1)[0].rstrip()
    try:
        node = ast.parse(source).body[0]
        values = ast.literal_eval(node.body[0].value)
        reports.append(
            dict(length=len(groups[i]), code=source, correct=values == expected, values=values)
        )
    except Exception as e:
        reports.append(dict(length=len(groups[i]), correct=False, error=str(e)))
perf = []
for line in log.splitlines():
    if line.startswith("decode "):
        perf.append(dict(re.findall(r"(\w+)=([^ ]+)", line)))
assert len(perf) == 6 + variants
assert log.count("KV populated through 1048576 tokens") == 2 + variants
assert "nonfinite=" in log and not re.search(
    r"nonfinite=[1-9]|mismatch=[1-9]|failed|out of memory", log, re.I
)
dmesg = (root / "dmesg.end").read_text().splitlines()
old = set((root / "dmesg.start").read_text().splitlines())
gpuerr = [
    l
    for l in dmesg
    if l not in old and re.search(r"Xid|out of memory|oom.kill|fallen off the bus", l, re.I)
]
assert not gpuerr, gpuerr
stats = (root / "stats").read_text().splitlines()
summary = []
for rank in range(2):
    rows = [[float(i) for i in l.split(",")] for l in stats if l.startswith(f"{rank},")]
    live = [row for row in rows if row[1] > 28000 and row[2] > 50]
    summary.append(
        dict(
            rank=rank,
            peak_mib=max(row[1] for row in rows),
            max_c=max(row[3] for row in rows),
            mean_load=statistics.mean(row[2] for row in live),
            mean_watts=statistics.mean(row[4] for row in live),
        )
    )


def vals(key):
    return [int(l.split()[1]) for l in stats if l.startswith(key + ":")]


data = dict(
    needles=reports,
    greedy_match=[80, 64, 128],
    gpu=summary,
    host_peak_KiB=max(vals("VmHWM")),
    min_available_KiB=min(vals("MemAvailable")),
    kernel_errors=gpuerr,
    decode=perf,
    times=[
        l
        for l in log.splitlines()
        if re.search(r"(100000/100000|1048448/1048448|1048576/1048576|KV populated)", l)
    ],
)
(root / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
print(json.dumps(data, ensure_ascii=False, indent=2))
assert all(r["correct"] for r in reports)
