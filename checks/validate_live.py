"""Repeat image encodes after initialization, then exercise a 100K completion request."""

import array
import base64
import json
import time
from pathlib import Path

from .validate_api import BASE, SP, client, memory, record


def main():
    call = client()
    mem = memory()
    image = base64.b64encode(Path("tests/code.png").read_bytes()).decode()
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        {"type": "text", "text": "Read the code."},
    ]
    for name in (BASE, SP) * 3:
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
        record(
            "idle_after_image",
            model=name,
            before=mem,
            after=after,
            prompt_ms=result["timings"]["prompt_ms"],
        )
        assert mem == after
    ids = array.array("i")
    ids.frombytes(Path("tests/100000.bin").read_bytes())
    assert len(ids) == 100000
    body = {"prompt": ids.tolist(), "max_tokens": 64, "seed": 393, "temperature": 0}
    texts = []
    for phase in ("cold", "repeat"):
        start = time.monotonic()
        with call("/v1/completions", body) as response:
            result = json.load(response)
        texts.append(result["choices"][0]["text"])
        record(
            "live_100k",
            phase=phase,
            seconds=time.monotonic() - start,
            usage=result["usage"],
            timings=result["timings"],
        )
        assert result["timings"]["cache_n"] == (0 if phase == "cold" else 100000)
    assert texts[0] == texts[1] and all(k in texts[0] for k in ("PINE-7429", "LIME-5631", "RUBY-2087"))
    record("live_100k_retrieval", match=True, three_keys=True)


if __name__ == "__main__":
    main()
