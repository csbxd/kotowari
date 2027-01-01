"""Verify the needle responses and telemetry, never executing model output."""

import ast
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

from tokenizers import Tokenizer

from checks.paths import TOKENIZER

if not __debug__:
    raise SystemExit("Run checks.assess without Python -O")
root = Path(sys.argv[1])
tok = Tokenizer.from_file(TOKENIZER)
assert (root / "rc").read_text().strip() == "0"
assert "full_prefill" in (root / "run.log").read_text()
assert (root / "ids").read_text().rstrip().endswith("done")
log = (root / "run.log").read_text()
weights = [
    {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}
    for line in log.splitlines()
    if line.startswith("loaded rank=")
]
assert len(weights) == 2 and {r["rank"] for r in weights} == {0, 1}
assert all(r["mismatch"] == r["plain"] == r["fallback"] == 0 for r in weights)
assert sum(r["verified_bytes"] for r in weights) == 58_575_355_904
assert sum(r["coded"] for r in weights) == 497
assert re.search(r"^full_prefill \S+ 1048576/1048576 .* nonfinite=0 ", log, re.MULTILINE)
assert re.search(r"^prefill \S+ 100000/100000 .* nonfinite=0$", log, re.MULTILINE)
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
        reports.append(dict(length=len(groups[i]), code=source, correct=values == expected, values=values))
    except Exception as e:
        reports.append(dict(length=len(groups[i]), correct=False, error=str(e)))
perf = []
for line in log.splitlines():
    if line.startswith("decode "):
        perf.append(dict(re.findall(r"(\w+)=([^ ]+)", line)))
assert len(perf) == 6 + variants
assert all(math.isfinite(float(d["tps"])) and float(d["tps"]) > 0 for d in perf)
assert [int(d["pos"]) for d in perf] == [25, 25, 100000, 100000] + [1048448] * (2 + variants)
assert [int(d["spec"]) for d in perf] == [0, 1] * 3 + [1] * variants
assert log.count("KV populated through 1048576 tokens") == 2 + variants
assert "nonfinite=" in log and not re.search(
    r"nonfinite=[1-9]|mismatch=[1-9]|failed|out of memory", log, re.I
)
dmesg = (root / "dmesg.end").read_text().splitlines()
old = set((root / "dmesg.start").read_text().splitlines())
gpuerr = [
    line
    for line in dmesg
    if line not in old and re.search(r"Xid|out of memory|oom.kill|fallen off the bus", line, re.IGNORECASE)
]
assert not gpuerr, gpuerr
stats = (root / "stats").read_text().splitlines()
settings = {}
if (root / "settings").exists():
    settings = dict(line.split("=", 1) for line in (root / "settings").read_text().splitlines())
    assert settings["exclusive"] in ("0", "1")
    assert int(settings["chunk"]) in (4096, 8192)
    assert int(settings["draft_width"]) == int(perf[1]["width"])
    assert f'communication tile={int(settings["link_tile"])}' in log
    # Bind the live executable and every synthetic token stream at both ends of the run.
    for item in (root / "inputs.sha256").read_text().splitlines():
        digest, name = item.split("  ", 1)
        assert name == "build/kotowari" or re.fullmatch("tests/[a-z0-9]+[.]bin", name)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
summary = []
for rank in range(2):
    rows = [[float(i) for i in line.split(",")] for line in stats if line.startswith(f"{rank},")]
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
    return [int(line.split()[1]) for line in stats if line.startswith(key + ":")]


others = vals("OtherGpuClients")
if settings:
    assert others and len(others) == len(vals("MemAvailable"))
    assert not max(others) or settings["exclusive"] == "0", "GPU contention during timed run"
peak = root / "cgroup.peak"
data = dict(
    settings=settings,
    gpu_client_samples=len(others),
    max_other_gpu_clients=max(others, default=None),
    cgroup_peak_bytes=int(peak.read_text()) if peak.exists() else None,
    loaded=sorted(weights, key=lambda r: r["rank"]),
    needles=reports,
    greedy_match=[80, 64, 128],
    gpu=summary,
    host_peak_KiB=max(vals("VmHWM")),
    min_available_KiB=min(vals("MemAvailable")),
    kernel_errors=gpuerr,
    decode=perf,
    times=[
        line
        for line in log.splitlines()
        if re.search(r"(100000/100000|1048448/1048448|1048576/1048576|KV populated)", line)
    ],
)
(root / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
print(json.dumps(data, ensure_ascii=False, indent=2))
assert all(r["correct"] for r in reports)
