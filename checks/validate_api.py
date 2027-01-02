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

from .harness_wire import completion_stream, decode, events, validate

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
                records = events(res)
                for name, data in records:
                    assert name is None
                    if data == "[DONE]":
                        assert next(records, None) is None
                        return chunks
                    chunk = decode(data)
                    assert "error" not in chunk
                    chunks.append(chunk)
                raise AssertionError("missing end event")
            result = decode(res.read())
            if params:
                validate(result, url, {"model": BASE, **params})
            return result

    chat = "/v1/chat/completions"
    raw = "/v1/completions"
    models = "/v1/models"
    ids = [r["id"] for r in api(models)["data"]]
    ctx = api("/props")["default_generation_settings"]["n_ctx"]
    expected = [BASE, SP]
    if os.getenv("KOTOWARI_TEST_DUAL") == "1":
        expected.extend(["glimmer", "glimmer-sp"])
    assert ids == expected and ctx == 1048576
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
            with e:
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
        return (ch["logprobs"]["content"][0]["logprob"], ch), r["timings"]

    refs = {model: sample(model, False)[0] for model in ids}
    mem = memory()
    assert len(mem) == 2 and mem[0][0] == mem[1][0]
    assert refs[BASE] != refs[SP]
    for model in ids:
        k = 64 if model in ("glimmer", "glimmer-sp") else 20
        params = dict(model=model, prompt=prompt, temperature=1, seed=393, max_tokens=12)
        defaults = api(raw, params)["choices"]
        assert api(raw, dict(params, top_k=k))["choices"] == defaults
        assert api(raw, dict(params, top_k=1))["choices"] == api(raw, dict(params, temperature=0))["choices"]
        record("top_k_default", model=model, k=k, override=True)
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
        assert fingerprint == refs[name or BASE]
        assert (t["prompt_n"] == 0) if hit else (t["cache_n"] == 0)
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
        "parallel_tool_calls": False,
        "temperature": 0,
        "max_tokens": 256,
        "reasoning_effort": "low",
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    }
    result = api(chat, args)["choices"][0]
    (tc,) = result["message"]["tool_calls"]
    assert result["finish_reason"] == "tool_calls" and tc["function"]["name"] == "get_weather"
    city = decode(tc["function"]["arguments"])["city"]
    assert isinstance(city, str) and "Paris" in city
    streamed = dict(
        args, model=BASE, stream=True, tool_choice="required", stream_options={"include_usage": True}
    )
    with call(chat, streamed) as response:
        frames = list(events(response))
    replay = validate(completion_stream(iter(frames), chat=True), chat, streamed)
    (replayed,) = replay.output["tool_calls"]
    assert replay.finish == "tool_calls" and replayed["function"] == tc["function"]
    fragments = sum(
        len(c["delta"].get("tool_calls", [])) for _, frame in frames[:-1] for c in decode(frame)["choices"]
    )
    assert fragments > 1
    args["messages"].extend(
        [replay.output, {"role": "tool", "tool_call_id": replayed["id"], "content": '{"celsius":23}'}]
    )
    answer = api(chat, dict(args, tool_choice="auto"))["choices"][0]
    record(
        "tool_round_trip",
        tool=tc["function"]["name"],
        city_ok=True,
        fragments=fragments,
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
        name, data = next(events(resp))
        assert name is None and data != "[DONE]"
        (first,) = decode(data)["choices"]
        assert first["text"] and first["finish_reason"] is None
    start = time.monotonic()
    assert sample(BASE, False)[0] == refs[BASE]
    elapsed = time.monotonic() - start
    after = memory()
    assert elapsed < 6 and [x[0] for x in after] == [x[0] for x in mem]
    record("memory_after_media", before=mem, after=after)
    record("abort", next_request_seconds=elapsed, cold_match=True, health=api("/health", authorized=False))


if __name__ == "__main__":
    test()
