"""Exclusive GPU checks. Emits only timings, digests, aggregate scores and fixture results."""

import asyncio
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from kotowari.protocol import Renderer
from kotowari.slot import MODELS, VOCAB, Slot

from .fixtures import visual


def record(kind, **values):
    print(json.dumps(dict(test=kind, **values)), flush=True)


def cosine(x, y):
    return (x * y).sum(-1) / np.linalg.norm(x, axis=-1) / np.linalg.norm(y, axis=-1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


async def check(slot):
    renderer = Renderer()

    async def run(body, chat=False):
        prompt, _, _ = renderer.prepare(body, chat, slot.scale, "dflash")
        timing = await slot.prefill(prompt, body)
        scores = await slot.rpc("scores", read=4 * VOCAB)
        assert np.isfinite(np.frombuffer(scores, "<f4")).all()
        return prompt, scores, timing

    async def tokens(pr_input, **args):
        start = time.monotonic()
        ids = [i async for i, _ in slot.generate(len(pr_input.ids), args)]
        return ids, len(ids) / (time.monotonic() - start)

    # A branch that changes the final partial tile after >2 full SWA wraps.
    text = "".join(f"Item {i}: purple orange pear.\n" for i in range(640))
    turns = [{"role": "user", "content": text + "Reply only with OK."}]
    args = {
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 29,
        "min_p": 0.025,
        "seed": 393,
        "max_tokens": 48,
    }
    for model in MODELS:
        body = dict(messages=turns, model=model, **args)
        p, _, _ = await run(body, True)
        ids, _ = await tokens(p, **body)
        body["messages"] = turns + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What fruit is in the last entry?"},
        ]
        p, hit, t1 = await run(body, True)
        a, _ = await tokens(p, **body)
        _, same, t2 = await run(body, True)
        p, cold, t3 = await run(dict(body, cache_prompt=False), True)
        b, _ = await tokens(p, **body)
        record(
            "multi_turn",
            model=model,
            length=len(p.ids),
            prior_output=len(ids),
            hit=t1,
            same=t2,
            cold=t3,
            cold_hash=digest(cold),
            hit_hash=digest(hit),
            same_hash=digest(same),
            same_tokens=a == b,
            max_abs=float(np.abs(np.frombuffer(cold, "<f4") - np.frombuffer(hit, "<f4")).max()),
            speedup=t3["prompt_ms"] / t1["prompt_ms"],
        )
        assert t1["cache_n"] > 2048 and t2["prompt_n"] == 0 and hit == cold == same and a == b
    code = Path("tests/short.bin").read_bytes()
    raw = np.frombuffer(code, "<i4").tolist()
    for seed, temp, k, p, minp, pen in [
        (0, 0, 0, 1, 0, 0),
        (393, 0.72, 40, 0.92, 0.02, 0),
        (42, 1.12, 75, 0.8, 0.005, 0.2),
        (7, 0.9, 0, 1, 0.01, 0),
        (-1, 0.45, 1, 0.7, 0.05, 0),
    ]:
        params = {
            "prompt": raw,
            "max_tokens": 96,
            "temperature": temp,
            "top_k": k,
            "top_p": p,
            "min_p": minp,
            "seed": seed,
            "presence_penalty": pen,
            "frequency_penalty": -pen / 2,
            "cache_prompt": False,
        }
        results = []
        for spec in ("off", "dflash"):
            pr, _, _ = await run(params)
            results.append(await tokens(pr, **dict(params, spec=spec)))
        (a, ta), (b, tb) = results
        record(
            "coupled",
            seed=seed,
            temperature=temp,
            top_k=k,
            top_p=p,
            min_p=minp,
            presence_penalty=pen,
            frequency_penalty=-pen / 2,
            count=len(a),
            same=a == b,
            off_tps=ta,
            dflash_tps=tb,
            off_sha=digest(np.asarray(a, "<i4").tobytes()),
            dflash_sha=digest(np.asarray(b, "<i4").tobytes()),
        )
        assert a == b and len(a) > 5

    async def free():
        return list(map(int, await slot.rpc("memory")))

    before = await free()
    body = visual()
    prompt, scores, stats = await run(body, True)
    image = prompt.images[0]
    rows = (
        np.frombuffer(await slot.rpc("features", read=image.count * 6656 * 4), "<f4")
        .reshape(-1, 6656)
        .astype(float)
    )
    ref, probe = [
        np.fromfile("tests/visual." + key, "<f4").reshape(rows.shape).astype(float)
        for key in ("ref", "probe")
    ]
    stable = cosine(ref, probe) >= 0.999
    c = cosine(rows, ref)
    np.savetxt(
        "validation/vision-rows.csv",
        np.stack((np.arange(len(c)), cosine(ref, probe), c), axis=1),
        fmt=["%d", "%.9g", "%.9g"],
        delimiter=",",
        header="row,probe_cosine,engine_cosine",
        comments="",
    )
    logits = np.frombuffer(scores, "<f4").astype(float)
    target = np.memmap("tests/visual.torch", dtype="<f4", mode="r").reshape(-1, VOCAB)[-1].astype(float)
    record(
        "vision",
        count=len(c),
        stable=int(stable.sum()),
        worst=float(c.min()),
        mean=float(c.mean()),
        stable_worst=float(c[stable].min()),
        stable_mean=float(c[stable].mean()),
        relative_rms=float(np.linalg.norm(rows - ref) / np.linalg.norm(ref)),
        final_logit_cosine=float(cosine(logits, target)),
        argmax=int(logits.argmax()),
        ref_argmax=int(target.argmax()),
        free_before=before,
        free_after=await free(),
        cold=stats,
    )
    assert np.isfinite(c).all() and c[stable].mean() > 0.99 and logits.argmax() == target.argmax()
    sequence, _ = await tokens(prompt, **body)
    np.concatenate((prompt.ids, np.asarray(sequence, "<i4"))).tofile("tests/visual-answer.bin")
    _, duplicate, t = await run(body, True)
    assert duplicate == scores and t["prompt_n"] == 0
    other = visual("label.webp", question="What is the text?")
    _, changed, u = await run(other, True)
    _, fresh, v = await run(dict(other, cache_prompt=False), True)
    assert changed == fresh and u["cache_n"] <= image.start
    record("media_prefix", same=t, different=u, cold=v, bit_equal=True)

    maximum = visual("max.png", question="Color?")
    pr, _, _ = renderer.prepare(maximum, True, 1.0, "dflash")
    im = pr.images[0]
    assert im.count == 4096
    await slot.rpc("begin", 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
    start = time.monotonic()
    await slot.rpc("vision", im.start, im.h, im.w, data=im.patches())
    elapsed = time.monotonic() - start
    feats = np.frombuffer(await slot.rpc("features", read=im.count * 6656 * 4), "<f4")
    record(
        "max_image",
        patches=im.w * im.h,
        tokens=im.count,
        seconds=elapsed,
        free_before=before,
        free_after=await free(),
        rms=float(np.sqrt((feats**2).mean())),
        finite=bool(np.isfinite(feats).all()),
    )
    assert np.isfinite(feats).all()


async def main():
    slot = Slot()
    await slot.start()
    try:
        await check(slot)
    finally:
        await slot.close()


if __name__ == "__main__":
    asyncio.run(main())
