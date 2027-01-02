"""Compare cold, full-vocabulary RPC rows after switching against independent direct loads.

Run checks.prompts first. Both index directories need model.idx, draft.idx, vision.idx
and direction.bin. Only the switched worker inherits KOTOWARI_DELTA_FILE and its SHA256.
"""

import argparse
import hashlib
import json
import math
import os
import signal
import struct
import subprocess
import time
from pathlib import Path

if __package__:
    from .model_ids import MODELS
else:
    from model_ids import MODELS

VOCAB, STEPS = 202048, 8
# Each model runs both immediately after a weight change and after a change of SP alone.
ORDERS = {"coder": (0, 1), "official": (2, 3), "dual": (2, 3, 0, 1, 3, 2, 1, 0)}
STOP = (200001, 200008)
ASSETS = ("direction.bin", "model.idx", "draft.idx", "vision.idx")


def check(ok, error):
    if not ok:
        raise ValueError(error)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rpc(proc, cmd, payload=b"", rows=0, limit=0):
    proc.stdin.write(cmd.encode() + b"\n" + payload)
    proc.stdin.flush()
    scores = proc.stdout.read(rows * VOCAB * 4)
    line = proc.stdout.readline(512)
    check(len(scores) == rows * VOCAB * 4 and line.endswith(b"\n"), f"short response to {cmd}")
    fields = line.split()
    check(fields[:1] == [b"ok"], f"worker failed on {cmd}")
    ids = [int(t) for t in fields[1:]]
    check((1 if limit else 0) <= len(ids) <= limit, f"wrong response count to {cmd}")
    check(all(0 <= t < VOCAB for t in ids) and not set(ids[:-1]).intersection(STOP), f"bad ID on {cmd}")
    return scores if rows else ids


def generate(proc, variant, tokens):
    # No save or restore. Every prefill starts at position zero, even on a repeat.
    start = time.perf_counter()
    rpc(proc, f"begin {variant} {variant & 1} 0 1 0 0 0 0 393 0")
    begin_ms = 1000 * (time.perf_counter() - start)
    n = len(tokens) // 4
    rpc(proc, f"forward 0 {n} 1", tokens)
    ids = rpc(proc, "first", limit=1)
    first = rpc(proc, "sampled_scores 1", rows=1)
    rows = [first]
    while len(ids) < STEPS and ids[-1] not in STOP:
        limit = STEPS - len(ids)
        block = rpc(proc, f"next {ids[-1]} {n + len(ids) - 1} {limit}", limit=limit)
        rows.append(rpc(proc, f"sampled_scores {len(block)}", rows=len(block)))
        ids.extend(block)
    scores = b"".join(rows)
    check(all(map(math.isfinite, memoryview(scores).cast("f"))), "nonfinite target score")
    return scores, sha(struct.pack(f"<{len(ids)}I", *ids)), sha(first), begin_ms


def run(args, stage, prompts):
    dual = stage == "dual"
    root = args.official if stage == "official" else args.coder
    env = os.environ.copy()
    delta = None
    if dual:
        delta = env["KOTOWARI_DELTA_SHA256"].lower()
        check(Path(env["KOTOWARI_DELTA_FILE"]).is_file(), "missing delta")
    else:
        for key in ("KOTOWARI_DELTA_FILE", "KOTOWARI_DELTA_SHA256"):
            env.pop(key, None)
    inputs = dict(worker=sha(args.binary.read_bytes()), prompts={k: sha(v) for k, v in prompts.items()})
    for name in ASSETS:
        inputs[name] = sha((root / name).read_bytes())
    refs = {}
    if dual:
        for name, directory in (("coder", args.coder), ("official", args.official)):
            baseline = json.loads((args.out / f"{name}.json").read_bytes())
            expected = {**inputs, **{f: sha((directory / f).read_bytes()) for f in ASSETS}}
            check(baseline["stage"] == name and baseline["inputs"] == expected, f"stale {name} capture")
            check(expected["direction.bin"] == inputs["direction.bin"], "different SP directions")
            for row in baseline["cases"]:
                refs[row["model"], row["prompt"]] = row
        for i, j in ((0, 2), (1, 3), (0, 1), (2, 3)):
            check(any(refs[MODELS[i], p]["sha256"] != refs[MODELS[j], p]["sha256"] for p in prompts),
                  "indistinguishable direct references")

    start = time.perf_counter()
    proc = subprocess.Popen(
        [args.binary.resolve(), "1048576", "4096", "0", "1", "1", "rpc"],
        cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    cases = []
    active = 0
    try:
        signal.alarm(300)
        check(proc.stdout.readline(512) == (b"ready delta1\n" if dual else b"ready\n"), "bad worker handshake")
        load_s = time.perf_counter() - start
        for logical in ORDERS[stage]:
            wire = logical if dual else logical % 2
            model = MODELS[logical]
            for prompt, data in prompts.items():
                signal.alarm(90)
                scores, ids_hash, first, ms = generate(proc, wire, data)
                item = dict(
                    model=model,
                    prompt=prompt,
                    cached_tokens=0,
                    tokens=len(data) // 4,
                    switched=active != wire // 2,
                    begin_ms=ms,
                    rows=len(scores) // (VOCAB * 4),
                    ids_sha256=ids_hash,
                    first_scores_sha256=first,
                    sha256=sha(scores),
                )
                active = wire // 2
                path = args.out / f"{model}-{prompt}.f32"
                if dual:
                    ref = refs[model, prompt]
                    raw = path.read_bytes()
                    check(sha(raw) == ref["sha256"] and len(raw) == len(scores), f"invalid reference {path}")
                    if raw != scores:
                        offset = next(i for i, (u, v) in enumerate(zip(raw, scores)) if u != v)
                        row, token = divmod(offset // 4, VOCAB)
                        raise ValueError(f"{model} {prompt} score mismatch at row {row} token {token}")
                    check(ids_hash == ref["ids_sha256"], f"{model} {prompt} different greedy tokens")
                else:
                    path.write_bytes(scores)
                cases.append(item)
        proc.stdin.close()
        check(proc.wait(timeout=30) == 0 and not proc.stdout.read(1), "unclean worker shutdown")
    finally:
        signal.alarm(0)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
    rows = sum(r["rows"] for r in cases)
    result = dict(stage=stage, inputs=inputs, delta_sha256=delta, load_s=load_s,
                  rows=rows, vocab=VOCAB, elements=rows * VOCAB, cases=cases)
    if dual:
        result.update(bit_exact=True, switches_ms=[r["begin_ms"] for r in cases if r["switched"]])
    (args.out / f"{stage}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def timeout(*_):
    raise TimeoutError("CUDA RPC stalled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*ORDERS, "direct", "all"), default="all")
    parser.add_argument("--binary", type=Path, default=Path("build/kotowari"))
    parser.add_argument("--coder", type=Path, default=Path("."))
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=Path("tests"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, timeout)
    prompts = {}
    for key in ("code", "zh", "reason", "narrow"):
        raw = (args.fixtures / f"{key}.bin").read_bytes()
        check(0 < len(raw) <= 4096 * 4 and len(raw) % 4 == 0, f"invalid {key} length")
        check(all(t < VOCAB for (t,) in struct.iter_unpack("<I", raw)), f"invalid {key} token")
        prompts[key] = raw
    stages = {"all": tuple(ORDERS), "direct": ("coder", "official")}.get(args.stage, (args.stage,))
    print(json.dumps({key: run(args, key, prompts) for key in stages}, allow_nan=False))


if __name__ == "__main__":
    main()
