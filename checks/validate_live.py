"""Test idle vision memory, stream startup and cold versus warm archive requests."""

import argparse
import array
import base64
import concurrent.futures
import json
import threading
import time
from pathlib import Path

from .harness_wire import check, completion_stream, decode, events
from .validate_api import BASE, SP, client, memory, record


def timed_stream(call, body):
    """Time the first nonempty text frame at the client, excluding keepalives."""
    first = None

    def observed(response):
        nonlocal first
        for name, data in events(response):
            if first is None and data != "[DONE]":
                if any(c.get("text") for c in decode(data).get("choices", [])):
                    first = time.monotonic()
            yield name, data

    start = time.monotonic()
    with call("/v1/completions", body) as response:
        result = completion_stream(observed(response), chat=False)
    check(first is not None, "no visible completion text")
    return result, (first - start) * 1000, time.monotonic() - start


def check_images(call):
    mem = memory()
    check(len(mem) == 2 and mem[0][0] == mem[1][0], "expected a single dual-card worker")
    done = threading.Event()

    def monitor():
        peak = [m[1] for m in mem]
        samples = 0
        while not done.is_set():
            snapshot = memory()
            check([m[0] for m in snapshot] == [m[0] for m in mem], "image workload changed worker")
            peak = [max(a, b[1]) for a, b in zip(peak, snapshot, strict=True)]
            samples += 1
            done.wait(0.05)
        return peak, samples

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        stats = pool.submit(monitor)
        try:
            for file in ("code.png", "max.png", "code.png"):
                image = base64.b64encode((Path("tests") / file).read_bytes()).decode()
                content = [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                    {"type": "text", "text": "Describe this image."},
                ]
                for name in (BASE, SP):
                    body = {
                        "model": name,
                        "messages": [{"role": "user", "content": content}],
                        "cache_prompt": False,
                        "max_tokens": 1,
                        "temperature": 0,
                    }
                    with call("/v1/chat/completions", body) as resp:
                        result = json.load(resp)
                    after = memory()
                    n = result["usage"]["prompt_tokens"]
                    check((n > 4096) == (file == "max.png"), "unexpected image token budget")
                    check(result["timings"]["cache_n"] == 0, "unexpected media cache hit")
                    record(
                        "idle_after_image",
                        model=name,
                        file=file,
                        prompt_tokens=n,
                        before_mib=[m[1] for m in mem],
                        after_mib=[m[1] for m in after],
                        prompt_ms=result["timings"]["prompt_ms"],
                    )
                    check(mem == after, "unexpected idle GPU allocation after image encoding")
        finally:
            done.set()
        peak, samples = stats.result()
    check(samples > 0, "no GPU memory observations")
    record("vision_peak", samples=samples, process_mib=peak)


def check_slow_media(call):
    image = base64.b64encode(Path("tests/code.png").read_bytes()).decode()
    body = {
        "model": BASE,
        "temperature": 0,
        "cache_prompt": False,
        "max_tokens": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Archive line 1234.\n" * 6400},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                ],
            }
        ],
    }
    start = time.monotonic()
    with call("/v1/chat/completions", body) as response:
        headers = (time.monotonic() - start) * 1000
        result = completion_stream(events(response), chat=True)
    ttft = result["timings"]["ttft_ms"]
    record("slow_media", header_ms=headers, ttft_ms=ttft, prompt_tokens=result["usage"]["prompt_tokens"])
    check(headers < 10000 and headers < ttft, "image stream opened only after long prefill")


def archive(call, length, budget):
    name = "live_100k" if length == 100000 else "live_1m"
    ids = array.array("i")
    ids.frombytes(Path(f"tests/{length}.bin").read_bytes())
    check(len(ids) == length, "wrong archive size")
    body = {
        "model": BASE,
        "prompt": ids.tolist(),
        "max_tokens": budget,
        "cache_salt": name,
        "seed": 393,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    texts = []
    for phase in ("cold", "repeat"):
        result, ttft, elapsed = timed_stream(call, body)
        texts.append(result["choices"][0]["text"])
        record(
            name,
            phase=phase,
            seconds=elapsed,
            client_ttft_ms=ttft,
            usage=result["usage"],
            timings=result["timings"],
        )
        cached = 0 if phase == "cold" else length
        check(
            result["usage"]["prompt_tokens"] == len(ids)
            and result["usage"]["prompt_tokens_details"]["cached_tokens"] == cached
            and result["timings"]["cache_n"] == cached,
            "incorrect HTTP cache accounting",
        )
    check(
        texts[0] == texts[1] and all(k in texts[0] for k in ("PINE-7429", "LIME-5631", "RUBY-2087")),
        "cold or warm retrieval failed",
    )
    record(name + "_retrieval", match=True, three_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="include long multimodal and 1M requests")
    args = parser.parse_args()
    call = client()
    check_images(call)
    if args.full:
        check_slow_media(call)
    archive(call, 100000, 64)
    if args.full:
        archive(call, 1048536, 40)


if __name__ == "__main__":
    main()
