"""Single owner of the engine pipe, prompt identity, and restorable prefix boundaries."""

import asyncio
import secrets
import time
from dataclasses import dataclass

import numpy as np

from .paths import PROJECT

CAP = 1048576
VOCAB = 202048
MODELS = ("coder393", "coder393-sp")


@dataclass
class Prompt:
    ids: np.ndarray
    images: list
    variant: tuple

    def common(self, other):
        if not other or self.variant != other.variant:
            return 0
        n = min(len(self.ids), len(other.ids))
        # No text/placeholder collision: compare the offsets, grids and exact image digests too.
        for a, b in zip(self.images, other.images):
            if (a.start, a.digest, a.h, a.w) != (b.start, b.digest, b.h, b.w):
                n = min(n, a.start, b.start)
                break
        if len(self.images) != len(other.images):
            longer = max(self.images, other.images, key=len)
            n = min(n, longer[min(len(self.images), len(other.images))].start)
        different = self.ids[:n] != other.ids[:n]
        return int(different.argmax()) if different.any() else n


def boundaries(n, chunk):
    # Never splice a GEMM/attention tile from a different cold execution.
    pos = 0
    while pos < n:
        size = min(max(pos, 128), chunk, n - pos)
        if 128 <= size < chunk:
            size = 1 << (size.bit_length() - 1)
        pos += size
        yield pos


class Slot:
    def __init__(self, chunk=8192, scale=1.0, width=8):
        self.chunk, self.scale, self.width = chunk, scale, width
        self.checkpoints = []
        self.prompt = None
        self.lock = asyncio.Lock()
        self.pending = 0
        self.proc = None

    async def start(self):
        self.proc = await asyncio.create_subprocess_exec(
            str(PROJECT / "build/kotowari"),
            str(CAP),
            str(self.chunk),
            "0",
            "1",
            "1",
            "rpc",
            cwd=PROJECT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        if await self.proc.stdout.readline() != b"ready\n":
            raise RuntimeError("worker failed to start")

    async def self_test(self):
        """Exercise text, projection, speculative decode and both vision streams before binding."""
        start = time.monotonic()
        begin = (0, 1, 0, 0, 0, 0, 393, 0)
        await self.rpc("begin", 1, self.scale, *begin)
        await self.rpc("forward", 0, 128, 1, data=np.full(128, 200000, "<i4").tobytes())
        first = int((await self.rpc("first"))[0])
        await self.rpc("next", first, 128, self.width)
        samples = []
        for _ in range(2):
            await self.rpc("begin", 0, 0, *begin)
            await self.rpc("vision", 1, 12, 36, data=bytes(12 * 36 * 1176 * 2))
            ids = np.asarray([200080] + [200092] * 108 + [200081], "<i4")
            await self.rpc("forward", 0, len(ids), 1, data=ids.tobytes())
            samples.append(await self.rpc("scores", read=4 * VOCAB))
            print("self-test free bytes", *map(int, await self.rpc("memory")), flush=True)
        if samples[0] != samples[1] or not np.isfinite(np.frombuffer(samples[0], "<f4")).all():
            raise RuntimeError("worker startup self-test failed")
        # No prompt or checkpoint was published. The first live prefill starts at zero.
        await self.rpc("begin", 0, 0, *begin)
        print(f"self-test passed in {time.monotonic() - start:.3f}s", flush=True)

    async def close(self):
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            await self.proc.wait()

    async def rpc(self, *args, data=None, read=0):
        pipe = self.proc.stdin
        pipe.write((" ".join(map(str, args)) + "\n").encode())
        if data is not None:
            pipe.write(data)
        await pipe.drain()
        raw = await self.proc.stdout.readexactly(read) if read else None
        fields = (await self.proc.stdout.readline()).split()
        if not fields or fields[0] != b"ok":
            raise RuntimeError("worker pipe closed")
        return raw if read else fields[1:]

    async def prefill(self, prompt, params, check=lambda: None):
        start = time.monotonic()
        use = params.get("cache_prompt", True)
        common = prompt.common(self.prompt) if use else 0
        n = len(prompt.ids)
        old = list(boundaries(len(self.prompt.ids), self.chunk)) if self.prompt else []
        plan = list(boundaries(n, self.chunk))
        shared = set()
        for a, b in zip(old, plan):
            if a != b or a > common:
                break
            shared.add(a)
        for at in self.checkpoints.copy():
            if at not in shared:
                await self.rpc("drop", at)
                self.checkpoints.remove(at)
        # Global KV before the checkpoint is immutable. Invalidate descendants
        # before forwarding new rows, even when a connection closes mid-request.
        self.prompt = prompt
        seed = params.get("seed")
        seed = secrets.randbits(64) if seed is None else seed % (1 << 64)
        await self.rpc(
            "begin",
            *prompt.variant,
            params.get("temperature", 1),
            params.get("top_p", 0.95),
            params.get("top_k", 20),
            params.get("min_p", 0),
            params.get("presence_penalty", 0),
            params.get("frequency_penalty", 0),
            seed,
            params.get("n_probs", 0),
        )
        cached = pos = max(self.checkpoints, default=0)
        if cached:
            await self.rpc("restore", cached)
        for image in prompt.images:
            check()
            if image.start + image.count > pos:
                try:
                    data = await asyncio.to_thread(image.patches)
                except Exception as exc:
                    raise ValueError("image decoding failed") from exc
                await self.rpc("vision", image.start, image.h, image.w, data=data)
        for end in plan:
            if end <= pos:
                continue
            check()
            await self.rpc(
                "forward", pos, end - pos, int(use or end == n), data=prompt.ids[pos:end].tobytes()
            )
            if use:
                if len(self.checkpoints) >= 16:
                    # Preserve the first small system-prefix boundary plus recent checkpoints.
                    await self.rpc("drop", self.checkpoints.pop(1))
                await self.rpc("save", end)
                self.checkpoints.append(end)
            pos = end
        return {
            "cache_n": cached,
            "prompt_n": n - cached,
            "prompt_ms": 1000 * (time.monotonic() - start),
        }

    async def generate(self, n, params, check=lambda: None):
        count = params["max_tokens"]
        width = 1 if params.get("spec") == "off" else self.width
        k = params.get("n_probs", 0)
        emitted = 0
        anchor = None
        while emitted < count:
            check()
            if anchor is None:
                fields = await self.rpc("first")
            else:
                fields = await self.rpc("next", anchor, n + emitted - 1, min(width, count - emitted))
            stride = 2 + 2 * k if k else 1
            for i in range(0, len(fields), stride):
                anchor = int(fields[i])
                emitted += 1
                probs = None
                if k:
                    probs = [(int(fields[j]), float(fields[j + 1])) for j in range(i, i + stride, 2)]
                yield anchor, probs
                if anchor in (200001, 200008):
                    return
