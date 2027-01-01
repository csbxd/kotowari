"""Exercise a running server from its GPU host.
Never print headers, prompts, reasoning, response bodies, or client configuration.
"""

import base64
import concurrent.futures
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE, SP = "coder393", "coder393-sp"
FIXTURES = Path("tests")


def client():
    path = os.environ.get("KOTOWARI_CLIENT_KEY_FILE", "~/.config/kotowari/client.key")
    auth = Path(path).expanduser().read_text().strip()
    if not auth:
        raise ValueError("Empty client credential")
    root = os.environ.get("KOTOWARI_TEST_URL", "http://127.0.0.1:8081").rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(endpoint, params=None, authorized=True):
        headers = {"Content-Type": "application/json"}
        if authorized:
            headers["Authorization"] = "Bearer " + auth
        return opener.open(
            urllib.request.Request(
                root + endpoint, json.dumps(params).encode() if params else None, headers
            ),
            timeout=180,
        )

    return call


def record(test, **fields):
    print(json.dumps(dict(test=test, **fields), ensure_ascii=False), flush=True)


def memory():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ]
    ).decode()
    return [[int(n) for n in s.split(",")] for s in output.splitlines() if int(s.split(",")[1]) > 20000]


def test():
    if not __debug__:
        raise RuntimeError("Run the HTTP verifier without Python -O")
    call = client()

    def api(url, params=None, authorized=True):
        with call(url, params, authorized) as res:
            if params and params.get("stream"):
                chunks = []
                for line in res:
                    if line.strip() == b"data: [DONE]":
                        return chunks
                    if line.startswith(b"data: "):
                        chunks.append(json.loads(line[6:]))
                raise AssertionError("missing end event")
            return json.load(res)

    chat = "/v1/chat/completions"
    raw = "/v1/completions"
    models = "/v1/models"
    ids = [r["id"] for r in api(models)["data"]]
    ctx = api("/props")["default_generation_settings"]["n_ctx"]
    assert ids == [BASE, SP] and ctx == 1048576
    record(
        "endpoint",
        health=api("/health", authorized=False),
        ids=ids,
        ctx=ctx,
    )
    for url, params, authorized, status in [
        (models, None, False, 401),
        (chat, {"model": "coder393-typo"}, True, 404),
        (chat, {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "bad"}, True, 400),
        (raw, {"prompt": "x", "max_tokens": 1048576}, True, 400),
        (raw, {"prompt": [-1]}, True, 400),
    ]:
        try:
            api(url, params, authorized)
        except urllib.error.HTTPError as e:
            assert e.code == status and "error" in json.load(e)
            record("error", url=url, status=status)
        else:
            raise AssertionError("request was not rejected")
    prompt = (
        " ".join(f"Entry {i} contains {i * 3} items." for i in range(48)) + "\nWhat is the total number?"
    )

    def sample(name, cache=True):
        params = {
            "prompt": prompt,
            "temperature": 0,
            "seed": 393,
            "n_probs": 5,
            "max_tokens": 5,
            "cache_prompt": cache,
        }
        if name:
            params["model"] = name
        r = api(raw, params)
        ch = r["choices"][0]
        assert (
            r["model"] == (name or BASE)
            and r["timings"]["cache_n"] == r["usage"]["prompt_tokens_details"]["cached_tokens"]
        )
        return (ch["logprobs"]["content"][0]["logprob"], ch["text"]), r["timings"]

    refs = {model: sample(model, False)[0] for model in ids}
    mem = memory()
    assert len(mem) == 2 and mem[0][0] == mem[1][0]
    assert refs[BASE] != refs[SP]
    # n_probs preserves the legacy per-token objects. Standard text
    # completions use parallel arrays. Compare an entirely visible code
    # continuation, since the legacy format also reports special tokens.
    for model in ids:
        params = dict(
            model=model,
            prompt="def binary_search(arr, target):\n",
            seed=393,
            temperature=0,
            max_tokens=8,
            cache_prompt=False,
        )
        old = api(raw, dict(params, n_probs=5))["choices"][0]
        new = api(raw, dict(params, logprobs=5))["choices"][0]
        legacy = old["logprobs"]["content"]
        standard = new["logprobs"]
        assert len(legacy) == 8 and [x["token"] for x in legacy] == standard["tokens"]
        assert old["text"] == new["text"] and old["finish_reason"] == new["finish_reason"]
        assert [x["logprob"] for x in legacy] == standard["token_logprobs"]
        record("probability_formats", model=model, positions=len(legacy), same=True)
    for name, hit in [
        (BASE, False),
        (BASE, True),
        (SP, False),
        (SP, True),
        (BASE, False),
        (SP, False),
        (None, False),
    ]:
        fingerprint, t = sample(name)
        assert fingerprint == refs[name or BASE] and (t["cache_n"] > 0) == hit
        assert memory() == mem
        record("alias", name=name, logprob=fingerprint[0], cached=t["cache_n"], cold_match=True, memory=mem)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [(m, pool.submit(sample, m, False)) for m in ids * 2]
        for m, future in jobs:
            result, t = future.result()
            assert result == refs[m]
            record("queue", model=m, cold_match=True, wait_ms=t["queue_ms"])
    for model in ids:
        for stream in [False, True]:
            args = {
                "model": model,
                "temperature": 0,
                "seed": 393,
                "max_tokens": 12,
                "stream": stream,
                "messages": [{"role": "user", "content": "Reply with just 42."}],
            }
            result = api(chat, args)
            chunks = result if stream else [result]
            assert chunks and all(c["model"] == model for c in chunks)
            record(
                "short_chat",
                model=model,
                stream=stream,
                chunks=len(chunks),
                finish=chunks[-1]["choices"][0]["finish_reason"],
            )
    prefix = "".join(f"Item {i}: purple orange pear.\n" for i in range(640))
    turns = [{"role": "user", "content": prefix + "Reply only with OK."}]
    first = {"model": BASE, "temperature": 0, "max_tokens": 8, "messages": turns}
    api(chat, first)
    more = turns + [
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "What fruit is in the last entry?"},
    ]
    warm = api(chat, dict(first, messages=more))
    cold = api(chat, dict(first, messages=more, cache_prompt=False))
    assert warm["choices"] == cold["choices"] and warm["timings"]["cache_n"] > 2048
    record(
        "ttft",
        hit=warm["timings"],
        cold=cold["timings"],
        speedup=cold["timings"]["ttft_ms"] / warm["timings"]["ttft_ms"],
    )
    for effort in ("low", "medium", "high", "xhigh"):
        args = {
            "messages": [{"role": "user", "content": "Calculate 17 + 25. Answer only with the number."}],
            "temperature": 0,
            "max_completion_tokens": 256,
            "reasoning_effort": effort,
        }
        r = api(chat, args)
        c = r["choices"][0]
        chunks = api(chat, dict(args, stream=True, stream_options={"include_usage": True}))
        assert (
            chunks[-1]["choices"] == [] and chunks[-2]["choices"][0]["finish_reason"] == c["finish_reason"]
        )
        for field in ("reasoning_content", "content"):
            assert "".join(e["choices"][0]["delta"].get(field, "") for e in chunks[:-1]) == c[
                "message"
            ].get(field, "")
        u = chunks[-1]["usage"]
        assert (
            u["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"]
            and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
        )
        record(
            "effort",
            effort=effort,
            reasoning_chars=len(c["message"].get("reasoning_content", "")),
            answer_ok="42" in c["message"]["content"],
            sse_equal=True,
            usage=u,
        )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current temperature by city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    args = {
        "messages": [
            {
                "role": "user",
                "content": "Use get_weather for Paris. After the tool returns, report the Celsius temperature.",
            }
        ],
        "tools": tools,
        "temperature": 0,
        "max_tokens": 256,
        "reasoning_effort": "low",
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    }
    result = api(chat, args)["choices"][0]
    tc = result["message"]["tool_calls"][0]
    assert result["finish_reason"] == "tool_calls" and tc["function"]["name"] == "get_weather"
    assert "Paris" in json.loads(tc["function"]["arguments"])["city"]
    chunks = api(chat, dict(args, stream=True, tool_choice="required"))
    parts = [d for e in chunks for d in e["choices"][0]["delta"].get("tool_calls", [])]
    assert (
        len(parts) > 1 and "".join(d["function"]["arguments"] for d in parts) == tc["function"]["arguments"]
    )
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    args["messages"].extend(
        [result["message"], {"role": "tool", "tool_call_id": tc["id"], "content": '{"celsius":23}'}]
    )
    answer = api(chat, dict(args, tool_choice="auto"))["choices"][0]
    record(
        "tool_round_trip",
        tool=tc["function"]["name"],
        arguments=json.loads(tc["function"]["arguments"]),
        fragments=len(parts),
        finish=result["finish_reason"],
        followup_correct="23" in answer["message"]["content"],
    )
    assert "23" in answer["message"]["content"]
    for model in ids:
        for file, question, expected in [
            (
                "code.png",
                "What integer does this function return? Reply only with the integer.",
                ["7429"],
            ),
            ("label.webp", "Transcribe the code exactly. Reply with the code only.", ["lime-5631"]),
            ("circle.jpg", "What color and shape is shown? Reply with two words.", ["red", "circle"]),
        ]:
            url = (
                "data:image/"
                + file.split(".")[-1].replace("jpg", "jpeg")
                + ";base64,"
                + base64.b64encode((FIXTURES / file).read_bytes()).decode()
            )
            args = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": url}},
                            {"type": "text", "text": question},
                        ],
                    }
                ],
                "max_tokens": 256,
                "reasoning_effort": "low",
                "temperature": 0,
            }
            result = api(chat, args)
            answer = result["choices"][0]["message"]["content"].lower()
            correct = all(word in answer for word in expected)
            record(
                "visual",
                file=file,
                model=model,
                expected=expected,
                correct=correct,
                timings=result["timings"],
            )
            assert correct
    args = {"prompt": "def binary_search(arr, target):\n", "temperature": 0, "max_tokens": 32}
    text = api(raw, args)["choices"][0]["text"]
    assert len(text) >= 8
    stop = text[3:8]
    chunks = api(raw, dict(args, stream=True, stop=stop))
    assert "".join(c["choices"][0]["text"] for c in chunks) == text.split(stop)[0]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    record("stop", cross_token=True)
    with call(
        raw, {"prompt": "def fibonacci(n):\n", "temperature": 0, "max_tokens": 32768, "stream": True}
    ) as resp:
        assert resp.readline().startswith(b"data: ")
    start = time.monotonic()
    assert sample(BASE, False)[0] == refs[BASE]
    elapsed = time.monotonic() - start
    after = memory()
    assert elapsed < 6 and [x[0] for x in after] == [x[0] for x in mem]
    record("memory_after_media", before=mem, after=after)
    record("abort", next_request_seconds=elapsed, cold_match=True, health=api("/health", authorized=False))


if __name__ == "__main__":
    test()
