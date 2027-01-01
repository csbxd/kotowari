"""Offline regression cases. Run python -m unittest checks.harness_test."""

import array
import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from http.client import HTTPResponse
from unittest.mock import patch

from .harness import BASE, CAP, SENTINEL, SP, Suite, chat, code, responses, stream
from .harness_wire import CHAT, RAW, RESP, Violation, decode, events, parse
from .validate_live import archive, check_images, timed_stream

TIMINGS = {"cache_n": 2, "prompt_n": 7, "predicted_n": 8, "queue_ms": 0, "ttft_ms": 1}


def reply(data, sse=True):
    """Drive stdlib's real chunked reader from bytes with no sockets."""
    mime = "text/event-stream" if sse else "application/json"
    raw = (data if sse else json.dumps(data)).encode()
    wire = io.BytesIO()
    wire.write(f"HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nTransfer-Encoding: chunked\r\n\r\n".encode())
    for i in range(0, len(raw), 13):
        part = raw[i : i + 13]
        wire.write(f"{len(part):X}\r\n".encode() + part + b"\r\n")
    wire.write(b"0\r\n\r\n")
    wire.seek(0)

    class Fake:
        def makefile(self, _):
            return io.BufferedReader(wire)

    resp = HTTPResponse(Fake())
    resp.begin()
    return resp


def usage(res=False):
    a, b = ("input_tokens", "output_tokens") if res else ("prompt_tokens", "completion_tokens")
    return {
        a: 9,
        b: 8,
        "total_tokens": 17,
        a + "_details": {"cached_tokens": 2, "cache_write_tokens": 7},
        b + "_details": {"reasoning_tokens": 1 if res else 0},
    }


def records(frames, typed=False):
    wire = ": ping\r\n\r\n"
    for i, frame in enumerate(frames):
        if typed:
            wire += "event: " + frame["type"] + "\r\n"
            frame = {"sequence_number": i, **frame}
        wire += "data: " + json.dumps(frame, ensure_ascii=False) + "\r\n\r\n"
    return wire if typed else wire + "data: [DONE]\r\n\r\n"


def chat_frames():
    head = {"object": "chat.completion.chunk", "id": "x", "model": BASE, "created": 1, "usage": None}
    frames = []
    for d in [{"role": "assistant", "content": ""}, {"content": "甲🌍"}, {}]:
        item = {"index": 0, "finish_reason": None if d else "stop", "delta": d, "logprobs": None}
        frames.append(dict(head, choices=[item]))
    frames[-1]["timings"] = TIMINGS
    frames.append(dict(head, choices=[], usage=usage()))
    return frames


def response_frames(partial=False):
    start = {
        "id": "r",
        "model": BASE,
        "object": "response",
        "created_at": 2,
        "store": False,
        "status": "in_progress",
        "output": [],
        "max_output_tokens": 8,
        "error": None,
    }
    status = "incomplete" if partial else "completed"
    part = {"type": "reasoning_text", "text": SENTINEL}
    rs = {"type": "reasoning", "id": "rs", "summary": [], "content": [part], "status": "completed"}
    args = '{"code":' if partial else '{"code":"007"}'
    fn = {
        "type": "function_call",
        "name": "screenshot",
        "call_id": "c",
        "id": "f",
        "arguments": args,
        "status": status,
    }
    result = dict(
        start,
        output=[rs, fn],
        usage=usage(True),
        status=status,
        incomplete_details={"reason": "max_output_tokens"} if partial else None,
    )
    text = {"item_id": "rs", "output_index": 0, "content_index": 0}
    call = {"item_id": "f", "output_index": 1}
    frames = [
        {"type": "response.created", "response": start},
        {"type": "response.in_progress", "response": start},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": dict(rs, status="in_progress", content=[]),
        },
        {"type": "response.content_part.added", **text, "part": dict(part, text="")},
        {"type": "response.reasoning_text.delta", **text, "delta": SENTINEL},
        {"type": "response.reasoning_text.done", **text, "text": SENTINEL},
        {"type": "response.content_part.done", **text, "part": part},
        {"type": "response.output_item.done", "output_index": 0, "item": rs},
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": dict(fn, status="in_progress", arguments=""),
        },
        {"type": "response.function_call_arguments.delta", **call, "delta": args[:3]},
        {"type": "response.function_call_arguments.delta", **call, "delta": args[3:]},
    ]
    if not partial:
        frames.extend(
            [
                {
                    "type": "response.function_call_arguments.done",
                    **call,
                    "arguments": args,
                    "name": fn["name"],
                },
                {"type": "response.output_item.done", "output_index": 1, "item": fn},
            ]
        )
    frames.append({"type": "response." + status, "response": result})
    return frames


class WireTest(unittest.TestCase):
    def test_chat(self):
        data = records(chat_frames())
        request = stream(CHAT, chat("x"))
        result = parse(reply(data), CHAT, request)
        self.assertEqual(result.answer, "甲🌍")
        self.assertEqual(result.cached, 2)
        for changed in [
            data.replace("[DONE]", "{}"),
            data + data,
            data[:-2],
            data.replace("甲", "<|message|>"),
            data.replace('"id": "x"', '"id": "other"', 1),
            data.replace('"cached_tokens": 2', '"cached_tokens": 3'),
        ]:
            with self.assertRaises(Violation):
                parse(reply(changed), CHAT, request)

    def test_chat_tool_fragments(self):
        frames = chat_frames()
        header = {"index": 0, "type": "function", "id": "c", "function": {"name": "f", "arguments": ""}}
        frame = frames.pop(1)
        calls = [
            header,
            {"index": 0, "function": {"arguments": '{"code":"007"'}},
            {"index": 0, "function": {"arguments": "}"}},
        ]
        for i, call in enumerate(calls):
            ch = dict(frame["choices"][0], delta={"tool_calls": [call]})
            frames.insert(1 + i, dict(frame, choices=[ch]))
        frames[-2]["choices"][0]["finish_reason"] = "tool_calls"
        sample = parse(reply(records(frames)), CHAT, stream(CHAT, chat("x")))
        self.assertIsNone(sample.output["content"])
        (tool,) = sample.output["tool_calls"]
        self.assertEqual((tool["id"], decode(tool["function"]["arguments"])), ("c", {"code": "007"}))
        calls[-1]["function"]["arguments"] = ',"code":"8"}'
        with self.assertRaisesRegex(Violation, "duplicate JSON key"):
            parse(reply(records(frames)), CHAT, stream(CHAT, chat("x")))

    def test_raw_legacy_finish_scores(self):
        def entry(text):
            top = {"token": "x", "bytes": [120], "logprob": -1.0}
            return dict(token=text, bytes=list(text.encode()), logprob=-0.5, top_logprobs=[top])

        body = stream(RAW, dict(model=SP, prompt=[32] * 9, n_probs=1, max_tokens=8))
        head = dict(model=SP, id="r", created=1, object="text_completion", usage=None)
        visible = [entry(c) for c in "abcdefg"]
        delta = dict(index=0, text="abcdefg", finish_reason=None, logprobs={"content": visible})
        stop = dict(index=0, text="", finish_reason="stop", logprobs={"content": [entry("<|eot|>")]})
        frames = [
            dict(head, choices=[delta]),
            dict(head, choices=[stop], timings=TIMINGS),
            dict(head, choices=[], timings=TIMINGS, usage=usage()),
        ]
        sample = parse(reply(records(frames)), RAW, body)
        self.assertEqual((sample.answer, sample.logs["content"][-1]["token"]), ("abcdefg", "<|eot|>"))
        with self.assertRaisesRegex(Violation, "incorrect identity"):
            parse(reply(records(frames)), RAW, dict(body, model=BASE))
        frames[-1]["timings"] = dict(TIMINGS, cache_n=0)
        with self.assertRaisesRegex(Violation, "finish timings"):
            parse(reply(records(frames)), RAW, body)
        frames[-1]["timings"] = TIMINGS
        stop["logprobs"] = None
        with self.assertRaisesRegex(Violation, "missing raw token"):
            parse(reply(records(frames)), RAW, body)

    def test_raw_offsets(self):
        logs = {
            "tokens": ["a", "b"],
            "text_offset": [3, 4],
            "token_logprobs": [-1, -1],
            "top_logprobs": [{"a": -1}, {"b": -1}],
        }
        result = {
            "model": BASE,
            "object": "text_completion",
            "id": "x",
            "timings": TIMINGS,
            "choices": [{"index": 0, "text": "ab", "logprobs": logs, "finish_reason": "stop"}],
            "usage": usage(),
        }
        body = dict(code(), prompt="A中🌍", logprobs=1)
        self.assertEqual(parse(reply(result, False), RAW, body).answer, "ab")
        logs["text_offset"] = [8, 9]
        with self.assertRaises(Violation):
            parse(reply(result, False), RAW, body)

    def test_live_clock_ignores_empty_frames_and_keepalives(self):
        head = dict(model=BASE, id="x", created=1, object="text_completion", usage=None)
        frames = [
            dict(head, choices=[dict(index=0, text=text, finish_reason=None, logprobs=None)])
            for text in ("", "中", "文")
        ]
        stop = dict(index=0, text="", finish_reason="stop", logprobs=None)
        frames += [dict(head, choices=[stop], timings=TIMINGS), dict(head, choices=[], usage=usage())]

        def call(_, body):
            return reply(records(frames))

        with patch("checks.validate_live.time.monotonic", side_effect=[2, 2.5, 3]):
            result, first_ms, total = timed_stream(call, {})
        self.assertEqual((result["choices"][0]["text"], first_ms, total), ("中文", 500, 1))
        del frames[1:3]
        with self.assertRaises(Violation):
            timed_stream(call, {})

    def test_live_full_window_replay(self):
        n, budget = CAP - 40, 40
        seen = []

        def call(path, body):
            self.assertEqual(path, RAW)
            self.assertEqual((body["model"], len(body["prompt"]), body["max_tokens"]), (BASE, n, budget))
            self.assertTrue(body["stream"] and body["stream_options"]["include_usage"])
            cached = n if seen else 0
            seen.append(cached)
            head = dict(model=BASE, id=str(cached), created=1, object="text_completion", usage=None)
            text = "PINE-7429 LIME-5631 RUBY-2087"
            delta = dict(index=0, text=text, finish_reason=None, logprobs=None)
            stop = dict(delta, text="", finish_reason="length")
            t = dict(TIMINGS, cache_n=cached, prompt_n=n - cached, predicted_n=budget)
            u = dict(usage(), prompt_tokens=n, completion_tokens=budget, total_tokens=CAP)
            u["prompt_tokens_details"] = dict(cached_tokens=cached, cache_write_tokens=n - cached)
            frames = [
                dict(head, choices=[delta]),
                dict(head, choices=[stop], timings=t),
                dict(head, choices=[], timings=t, usage=u),
            ]
            return reply(records(frames))

        ids = (array.array("i", [32]) * n).tobytes()
        with (
            patch("checks.validate_live.Path.read_bytes", return_value=ids),
            patch("checks.validate_live.record"),
        ):
            archive(call, n, budget)
        self.assertEqual(seen, [0, n])

    def test_idle_memory_drift_after_image(self):
        caller = threading.current_thread()
        before = [[17, 25999], [17, 26999]]
        snapshots = iter([before, [[17, 25999], [17, 27000]]])

        def memory():
            return next(snapshots) if threading.current_thread() is caller else before

        def call(path, body):
            image = body["messages"][0]["content"][0]["image_url"]["url"]
            self.assertEqual(path, CHAT)
            self.assertEqual((image, body["cache_prompt"]), ("data:image/png;base64,eA==", False))
            u = dict(usage(), prompt_tokens=147, completion_tokens=1, total_tokens=148)
            u["prompt_tokens_details"] = dict(cached_tokens=0, cache_write_tokens=0)
            t = dict(TIMINGS, cache_n=0, prompt_n=147, predicted_n=1, prompt_ms=1)
            message = dict(role="assistant", content="")
            choice = dict(index=0, message=message, finish_reason="length", logprobs=None)
            result = dict(
                id="c", model=BASE, object="chat.completion", usage=u, timings=t, choices=[choice]
            )
            return reply(result, False)

        with (
            patch("checks.validate_live.Path.read_bytes", return_value=b"x"),
            patch("checks.validate_live.memory", side_effect=memory),
            patch("checks.validate_live.record"),
            self.assertRaisesRegex(Violation, "idle GPU allocation"),
        ):
            check_images(call)

    def test_responses_completed_and_incomplete(self):
        for partial in (True, False):
            frames = response_frames(partial)
            request = responses("x", max_output_tokens=8)
            sample = parse(reply(records(frames, True)), RESP, stream(RESP, request))
            other = dict(frames[-1]["response"], id="new")
            sample.same(parse(reply(other, False), RESP, request))
            self.assertFalse(sample.answer)
            self.assertEqual(sample.reasoning, SENTINEL)
            self.assertEqual(sample.output[-1]["call_id"], "c")

    def test_responses_integrity(self):
        request = stream(RESP, responses("x", max_output_tokens=8))
        for index, change in [
            (4, {"sequence_number": 0}),
            (5, {"text": "changed"}),
            (9, {"item_id": "c"}),
            (11, {"arguments": "{}"}),
            (12, {"output_index": 0}),
        ]:
            frames = response_frames()
            frames[index].update(change)
            with self.assertRaises(Violation):
                parse(reply(records(frames, True)), RESP, request)
        partial = response_frames(True)
        partial.insert(-1, response_frames()[-2])
        for data in [records(partial, True), records(response_frames(), True) + "data: [DONE]\n\n"]:
            with self.assertRaises(Violation):
                parse(reply(data), RESP, request)

    def test_sse_and_json(self):
        self.assertEqual(list(events(reply("data: [\ndata: ]\n\n"))), [(None, "[\n]")])
        for raw in ['{"a":1,"a":2}', "[NaN]"]:
            with self.assertRaises(Violation):
                decode(raw)

    def test_reports_are_sanitized(self):
        suite = Suite(None)
        capture = io.StringIO()

        def malformed():
            raise ValueError(SENTINEL)

        with redirect_stdout(capture):
            suite.run("invalid", malformed)
            sample = parse(
                reply(records(response_frames(), True)),
                RESP,
                stream(RESP, responses("x", max_output_tokens=8)),
            )
            suite.note("synthetic", sample)
        self.assertNotIn(SENTINEL, json.dumps(suite.report) + capture.getvalue())
        self.assertFalse(suite.report["checks"]["invalid"]["ok"])
