"""Strict, in-memory OpenAI wire checks for the kotowari live harness."""

import http.client
import json
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

CHAT = "/v1/chat/completions"
RAW = "/v1/completions"
RESP = "/v1/responses"


class Violation(Exception):
    """Only static check labels and counters may be included in these errors."""


def check(condition, label):
    if not condition:
        raise Violation(label)


def number(n):
    return type(n) in (int, float) and math.isfinite(n)


def natural(n):
    return type(n) is int and n >= 0


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def decode(raw):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def invalid(_):
        raise Violation("nonfinite JSON number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


class Client:
    """No proxy, retries, redirects, stored credentials or environment defaults."""

    def __init__(self, url, key, timeout):
        u = urlsplit(url)
        check(
            u.scheme == "http"
            and u.hostname in ("127.0.0.1", "::1")
            and u.port
            and u.username is None
            and u.path in ("", "/")
            and not u.query
            and not u.fragment,
            "expected a loopback HTTP origin with an explicit port",
        )
        check(key and all(33 <= b <= 126 for b in key), "invalid temporary key file")
        self.host, self.port, self.timeout = u.hostname, u.port, timeout
        self.auth = b"Bearer " + key

    @contextmanager
    def send(self, path, body=None, auth=True):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            headers = {"Authorization": self.auth} if auth else {}
            if body is not None:
                headers["Content-Type"] = "application/json"
                if not isinstance(body, bytes):
                    body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            conn.request("GET" if body is None else "POST", path, body, headers)
            yield conn
        finally:
            conn.close()

    def request(self, path, body=None, auth=True, status=200):
        with self.send(path, body, auth) as conn, conn.getresponse() as response:
            check(response.status == status, f"expected HTTP {status}, got {response.status}")
            if status == 200 and path in (RAW, CHAT, RESP):
                return parse(response, path, body)
            check(response.headers.get_content_type() == "application/json", "expected JSON")
            if status == 429:
                check(response.headers.get("Retry-After") == "1", "missing retry interval")
            if status == 401:
                check(response.headers.get("WWW-Authenticate") == "Bearer", "missing challenge")
            return decode(response.read())


def events(response):
    """Consume complete SSE records, including EOF. Ignore keepalive comments."""
    check(response.headers.get_content_type() == "text/event-stream", "expected SSE")
    name, data = None, []
    for line in response:
        check(line.endswith(b"\n"), "partial SSE line")
        line = line.rstrip(b"\r\n").decode("utf-8")
        if not line:
            if data:
                yield name, "\n".join(data)
            else:
                check(name is None, "event without data")
            name, data = None, []
        elif not line.startswith(":"):
            key, sep, value = line.partition(":")
            check(sep and key in ("event", "data"), "unexpected SSE field")
            value = value.removeprefix(" ")
            if key == "event":
                check(name is None, "duplicate SSE event name")
                name = value
            else:
                data.append(value)
    check(not data and name is None, "missing blank line at end of SSE")


def response_stream(records):
    """Verify every event against the terminal snapshot, including item.done.

    The service serializes items in output order. Codex reads calls at item.done,
    whereas OpenCode can consume function_call_arguments.done separately.
    """
    frames = []
    for name, data in records:
        check(name and data != "[DONE]", "missing typed Responses event")
        frame = decode(data)
        check(frame["type"] == name, "event name/type mismatch")
        check(frame["sequence_number"] == len(frames), "sequence_number gap")
        check(name not in ("response.failed", "error"), "Responses generation failed")
        frames.append(frame)
    check(len(frames) >= 3, "missing Responses lifecycle events")
    result = frames[-1]["response"]
    status = result["status"]
    check(status in ("completed", "incomplete"), "invalid terminal response")
    it = iter(frames)

    def take(kind, **fields):
        frame = next(it, None)
        check(frame and frame["type"] == "response." + kind, "expected response." + kind)
        check(all(frame[k] == v for k, v in fields.items()), "inconsistent " + kind)
        return frame

    for kind in ("created", "in_progress"):
        start = take(kind)["response"]
        check(start["status"] == "in_progress" and start["output"] == [], "invalid initial state")
        for key in ("object", "id", "model", "created_at"):
            check(start[key] == result[key], "response identity changed")

    for i, item in enumerate(result["output"]):
        call = item["type"] == "function_call"
        added = dict(item, status="in_progress")
        added.update({"arguments": ""} if call else {"content": []})
        take("output_item.added", output_index=i, item=added)
        link = {"output_index": i, "item_id": item["id"]}
        if call:
            kind, text = "function_call_arguments", item["arguments"]
        else:
            (part,) = item["content"]
            kind, text = part["type"], part["text"]
            check(kind in ("output_text", "reasoning_text"), "bad text channel")
            link["content_index"] = 0
            take("content_part.added", **link, part=dict(part, text=""))
        pos = 0
        while pos < len(text):
            delta = take(kind + ".delta", **link)["delta"]
            check(delta and text.startswith(delta, pos), "delta disagrees with snapshot")
            pos += len(delta)
        if call:
            if item["status"] != "completed":
                # A partial argument prefix must not trigger tool execution.
                continue
            take(kind + ".done", **link, arguments=text, name=item["name"])
        else:
            take(kind + ".done", **link, text=text)
            take("content_part.done", **link, part=part)
        take("output_item.done", output_index=i, item=item)
    take(status, response=result)
    check(next(it, None) is None, "extra Responses events")
    return result


def completion_stream(records, chat):
    """Reconstruct a regular response while enforcing Chat/Completions framing."""
    head, logs, calls = {}, {}, []
    message = {"role": "assistant", "content": ""}
    finish = usage = timings = None
    for index, (name, data) in enumerate(records):
        check(name is None, "unexpected named completion event")
        if data == "[DONE]":
            check(finish and usage is not None, "premature [DONE]")
            check(next(records, None) is None, "event after [DONE]")
            break
        chunk = decode(data)
        check("error" not in chunk, "completion generation failed")
        check(usage is None, "expected [DONE] after usage")
        identity = {k: chunk[k] for k in ("id", "model", "object", "created")}
        if index == 0:
            head = identity
        check(identity == head, "inconsistent chunk identity")
        if finish:
            check(chunk["choices"] == [] and isinstance(chunk["usage"], dict), "bad usage tail")
            check(chunk.get("timings", timings) == timings, "usage changed finish timings")
            usage = chunk["usage"]
            continue
        (choice,) = chunk["choices"]
        check(choice["index"] == 0 and chunk["usage"] is None, "unexpected index or early usage")
        for key, entries in (choice["logprobs"] or {}).items():
            check(isinstance(entries, list), "invalid probability delta")
            logs.setdefault(key, []).extend(entries)
        finish = choice["finish_reason"]
        if finish is not None:
            check(choice["delta"] == {} if chat else choice["text"] == "", "data in finish frame")
            timings = chunk["timings"]
            continue
        if not chat:
            message["content"] += choice["text"]
            continue
        delta = choice["delta"]
        if index == 0:
            check(delta.get("role") == "assistant", "missing initial role")
        else:
            check("role" not in delta, "repeated assistant role")
        check(set(delta) <= {"role", "content", "reasoning_content", "tool_calls"}, "bad delta")
        for key in ("content", "reasoning_content"):
            if key in delta:
                message[key] = message.get(key, "") + delta[key]
        for call in delta.get("tool_calls", []):
            i, fn = call["index"], call["function"]
            check(natural(i) and i <= len(calls), "bad tool index")
            if i == len(calls):
                calls.append(
                    {
                        "id": call["id"],
                        "type": call["type"],
                        "function": {"name": fn["name"], "arguments": ""},
                    }
                )
            else:
                check(
                    set(call) == {"index", "function"} and set(fn) == {"arguments"},
                    "repeated tool identity",
                )
            calls[i]["function"]["arguments"] += fn["arguments"]
    else:
        raise Violation("missing [DONE]")
    if calls:
        message.update(tool_calls=calls, content=message["content"] or None)
    choice = {"index": 0, "finish_reason": finish, "logprobs": logs or None}
    choice.update({"message": message} if chat else {"text": message["content"]})
    return dict(head, choices=[choice], usage=usage, timings=timings)


def verify_logprobs(body, choice, chat, text):
    logs = choice["logprobs"]
    legacy = not chat and body.get("logprobs") is None and bool(body.get("n_probs"))
    if not legacy and (body.get("logprobs") is None or body.get("logprobs") is False):
        check(logs is None, "unsolicited logprobs")
        return
    if not text and not legacy:
        check(logs is None, "non-visible token has logprobs")
        return

    def probability(v):
        return number(v) and v <= 0

    if chat or legacy:
        check(
            isinstance(logs, dict) and set(logs) == {"content"} and logs["content"],
            "invalid token logprobs",
        )
        count = body["n_probs"] if legacy else body.get("top_logprobs", body.get("n_probs", 0))
        visible = bytearray()
        for token in logs["content"]:
            top = token["top_logprobs"]
            check(len(top) == count, "wrong top count")
            for t in [token, *top]:
                check(probability(t["logprob"]), "invalid token probability")
                check(bytes(t["bytes"]).decode("utf8", "replace") == t["token"], "token/byte mismatch")
            visible.extend(token["bytes"])
        # Raw n_probs includes EOS and stopped tokens, even on the finish frame.
        if legacy:
            check(visible.decode("utf8", "replace").startswith(text), "wrong legacy token bytes")
        else:
            check(visible == text.encode(), "Chat probabilities cover different bytes")
        return
    names = ("tokens", "text_offset", "token_logprobs", "top_logprobs")
    check(set(logs) == set(names), "invalid text logprobs")
    tokens, offsets, selected, top = [logs[k] for k in names]
    check(
        tokens and len(tokens) == len(offsets) == len(selected) == len(top),
        "unaligned completion probabilities",
    )
    if isinstance(body["prompt"], str):
        check(offsets[0] == len(body["prompt"]), "wrong Unicode offset origin")
    check(all(natural(v) for v in offsets) and offsets == sorted(offsets), "backwards offsets")
    if "\ufffd" not in "".join(tokens):
        check("".join(tokens) == text, "text probabilities do not reconstruct output")
        check(
            all(b == a + len(t) for a, b, t in zip(offsets, offsets[1:], tokens)),
            "incorrect completion offset",
        )
    check(all(probability(p) for p in selected), "invalid selected probability")
    for d in top:
        check(
            isinstance(d, dict)
            and len(d) <= body["logprobs"]
            and bool(d) == bool(body["logprobs"])
            and all(probability(p) for p in d.values()),
            "invalid completion alternatives",
        )


MARKER = re.compile(
    r"<\|(?:start|message|eom|eot|end_of_text|patch)\|>|"
    r"\bto=(?:self|user|commentary)\b|</?think>|</?atem:"
)


@dataclass(repr=False)
class Sample:
    id: str
    output: object
    answer: str
    reasoning: str
    finish: str
    logs: object
    n: int
    generated: int
    reasoning_tokens: int
    cached: int
    timings: dict

    def same(self, other):
        def normalized(v):
            if isinstance(v, list):
                return [normalized(i) for i in v]
            if isinstance(v, dict):
                return {k: normalized(x) for k, x in v.items() if k not in ("id", "call_id")}
            return v

        check(self.id != other.id, "reused response id")
        check(self.finish == other.finish, "finish changed on replay")
        check(
            (self.n, self.generated, self.reasoning_tokens)
            == (other.n, other.generated, other.reasoning_tokens),
            "usage changed on replay",
        )
        check(normalized(self.output) == normalized(other.output), "output changed on replay")
        check(self.logs == other.logs, "probabilities changed on replay")


def parse(response, path, body):
    check(response.status == 200, f"unexpected HTTP {response.status}")
    if body.get("stream"):
        records = events(response)
        obj = response_stream(records) if path == RESP else completion_stream(records, path == CHAT)
    else:
        check(response.headers.get_content_type() == "application/json", "expected JSON body")
        obj = decode(response.read())
    return validate(obj, path, body)


def validate(obj, path, body):
    """Check both decoded JSON and a reconstructed completion stream."""
    chat, responses = path == CHAT, path == RESP
    stream = body.get("stream", False)
    check(nonempty(obj["id"]) and obj["model"] == body["model"], "incorrect identity")
    usage, reason, logs, calls = obj["usage"], "", None, []
    if responses:
        first, second = "input_tokens", "output_tokens"
        limit = body["max_output_tokens"]
        check(
            obj["object"] == "response" and obj["store"] is False and obj["error"] is None,
            "invalid Responses envelope",
        )
        check(obj["max_output_tokens"] == limit, "wrong budget echo")
        finish = obj["status"]
        check(finish in ("completed", "incomplete"), "bad response status")
        expected = {"reason": "max_output_tokens"} if finish == "incomplete" else None
        check(obj["incomplete_details"] == expected, "wrong incomplete_details")
        output, text = obj["output"], ""
        check(
            isinstance(output, list) and len({i["id"] for i in output}) == len(output),
            "duplicate output item",
        )
        for i, item in enumerate(output):
            status = finish if i == len(output) - 1 else "completed"
            check(nonempty(item["id"]) and item["status"] == status, "invalid item status")
            if item["type"] == "function_call":
                check(item["id"] != item["call_id"], "call_id conflated with item id")
                calls.append((item["call_id"], item))
            else:
                (part,) = item["content"]
                if item["type"] == "reasoning":
                    check(
                        item["summary"] == []
                        and item.get("encrypted_content") is None
                        and part["type"] == "reasoning_text",
                        "invalid reasoning item",
                    )
                    reason += part["text"]
                else:
                    check(
                        item["type"] == "message"
                        and item["role"] == "assistant"
                        and item["phase"] in ("commentary", "final_answer")
                        and part["type"] == "output_text"
                        and isinstance(part["annotations"], list),
                        "invalid output message",
                    )
                    text += part["text"]
        timings = {}
    else:
        first, second = "prompt_tokens", "completion_tokens"
        limit = body.get("max_completion_tokens", body.get("max_tokens"))
        kind = "chat.completion.chunk" if stream else "chat.completion"
        check(obj["object"] == (kind if chat else "text_completion"), "wrong object")
        (choice,) = obj["choices"]
        finish, logs, timings = choice["finish_reason"], choice["logprobs"], obj["timings"]
        check(choice["index"] == 0 and finish in ("stop", "length", "tool_calls"), "bad completion choice")
        if chat:
            output = choice["message"]
            check(
                output["role"] == "assistant"
                and set(output) <= {"role", "content", "reasoning_content", "tool_calls"},
                "unexpected assistant fields",
            )
            reason, text = output.get("reasoning_content", ""), output["content"]
            for call in output.get("tool_calls", []):
                check(call["type"] == "function", "invalid tool type")
                calls.append((call["id"], call["function"]))
            if calls and text is None:
                text = ""
        else:
            text = output = choice["text"]
        check(finish == "length" or bool(calls) == (finish == "tool_calls"), "bad tool finish")
        verify_logprobs(body, choice, chat, text)
        if not chat and body.get("n_probs") and body.get("logprobs") is None:
            check(len(logs["content"]) == usage[second], "missing raw token probabilities")
    check(isinstance(text, str) and isinstance(reason, str), "bad output channel")
    if path != RAW:
        check(not MARKER.search(text) and not MARKER.search(reason), "leaked native control syntax")
    check(len({i for i, _ in calls}) == len(calls), "duplicate call id")
    if body.get("parallel_tool_calls") is False:
        check(len(calls) <= 1, "parallel call when disabled")
    if body.get("tool_choice") == "none" or body.get("tools") == []:
        check(not calls, "call when tools disabled")
    for i, fn in calls:
        check(
            nonempty(i) and nonempty(fn["name"]) and isinstance(fn["arguments"], str),
            "malformed tool invocation",
        )
        if finish == "tool_calls" or fn.get("status") == "completed":
            check(isinstance(decode(fn["arguments"]), dict), "arguments not a JSON object")
    n, generated = usage[first], usage[second]
    details = usage[first + "_details"]
    cached, written = details["cached_tokens"], details["cache_write_tokens"]
    reasoning = usage[second + "_details"]["reasoning_tokens"]
    check(
        all(natural(v) for v in (n, generated, cached, written, reasoning, usage["total_tokens"]))
        and n
        and 0 < generated <= limit
        and cached <= n
        and reasoning <= generated
        and usage["total_tokens"] == n + generated,
        "invalid token accounting",
    )
    if finish in ("length", "incomplete"):
        check(generated == limit, "early truncation")
    if reason:
        check(reasoning > 0, "missing reasoning usage")
    if body.get("cache_prompt", True):
        check(written + cached == n, "incorrect cache write accounting")
    else:
        check(cached == written == 0, "cache active while disabled")
    if not responses:
        check(
            timings["cache_n"] == cached
            and timings["prompt_n"] + cached == n
            and timings["predicted_n"] == generated
            and all(number(timings[k]) and timings[k] >= 0 for k in ("ttft_ms", "queue_ms")),
            "timings disagree with usage",
        )
    return Sample(obj["id"], output, text, reason, finish, logs, n, generated, reasoning, cached, timings)
