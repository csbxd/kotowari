"""Exercise an idle, dedicated local Rust server with synthetic requests.

    python -m checks.harness --url http://127.0.0.1:18081 \
        --key-file /path/to/temporary-test-key --out fresh-result.json

Use --only SECTION [SECTION ...] for targeted reruns. Vision and tool cases
need Pillow. No installed client or model configuration is read. The fixtures
exercise OpenCode/Codex wire shapes, not those clients' executables. This
measures HTTP observables, not layerwise BF16 or logits equivalence.

Exit bits: 1 for a protocol, cache, transport or harness failure, 2 for a
model answer mismatch. Only aggregate numbers and fixed check labels leave
memory. No generated arguments are executed and no tools contact other hosts.
"""

import argparse
import base64
import io
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from .harness_wire import (
    CHAT,
    RAW,
    RESP,
    Client,
    Violation,
    check,
    decode,
    events,
    nonempty,
    parse,
)

BASE, SP = "coder393", "coder393-sp"
CAP = 1_048_576
DEFAULT = {"model": BASE, "seed": 393, "temperature": 0, "spec": "off"}
SENTINEL = "private_synthetic_89317"
TOOL = {
    "name": "screenshot",
    "description": "Get the code screenshot for the supplied three-character identifier.",
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
}
FUNCTION = {"type": "function", **TOOL}
ARCHIVE = dict(TOOL, name="archive", description="Archive a screenshot without returning it.")
NAMESPACE = {"type": "namespace", "name": "ui", "description": "Screen tools", "tools": [FUNCTION]}
TASK = (
    "Call screenshot with the string code 007, preserving both leading zeros. "
    "After the screenshot arrives, reply only with the integer returned by the function."
)


def msg(role, content, **extra):
    return dict(role=role, content=content, **extra)


def chat(question, **extra):
    return {
        **DEFAULT,
        "messages": [msg("user", question)],
        "max_completion_tokens": 160,
        "reasoning_effort": "low",
        **extra,
    }


def responses(question, **extra):
    return {
        **DEFAULT,
        "store": False,
        "input": [msg("user", question)],
        "reasoning": {"effort": "low", "summary": "auto"},
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 160,
        **extra,
    }


def stream(path, body):
    options = {"include_obfuscation": False} if path == RESP else {"include_usage": True}
    return dict(body, stream=True, stream_options=options)


def screenshot(value):
    """504 x 168 gives 108 native visual positions, plus two delimiters."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (504, 168), "#1e2634")
    try:
        font = ImageFont.truetype("DejaVuSansMono-Bold.ttf", 38)
    except OSError:
        font = ImageFont.load_default(size=38)
    draw = ImageDraw.Draw(im)
    draw.text((20, 27), "def answer():", fill="#94d4ff", font=font)
    draw.text((20, 88), f"    return {value}", fill="#fbd794", font=font)
    png = io.BytesIO()
    im.save(png, format="PNG")
    return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")


def image(url, detail="high"):
    return {"type": "image_url", "image_url": {"url": url, "detail": detail}}


def input_text(text):
    return {"type": "input_text", "text": text}


def forced(path, namespace=False):
    if path == CHAT:
        return chat(
            TASK,
            tools=[{"type": "function", "function": t} for t in (ARCHIVE, TOOL)],
            tool_choice={"type": "function", "function": {"name": TOOL["name"]}},
            parallel_tool_calls=False,
            stop="007",
        )
    choice = {"type": "function", "name": TOOL["name"]}
    if namespace:
        choice["namespace"] = "ui"
    return responses(
        TASK,
        tools=[{"type": "function", **ARCHIVE}, NAMESPACE if namespace else FUNCTION],
        tool_choice=choice,
        parallel_tool_calls=False,
        stop="007",
    )


def code(model=BASE):
    return {
        **DEFAULT,
        "model": model,
        "max_tokens": 8,
        "logprobs": 3,
        "prompt": "def binary_search(arr, target):\n",
    }


def rejected(client, path, body, status=400, code="invalid_request_error", auth=True):
    result = client.request(path, body, auth=auth, status=status)
    err = result["error"]
    kind = {401: "authentication_error", 429: "rate_limit_error"}.get(status, "invalid_request_error")
    check(
        err["code"] == code and err["type"] == kind and "param" in err and nonempty(err["message"]),
        "incorrect OpenAI error envelope",
    )
    check(SENTINEL not in json.dumps(result), "input reflected in error")


def invalid_cases():
    """Use a short budget if a candidate mistakenly accepts a negative case."""
    raw = dict(code(), prompt=SENTINEL, max_tokens=1)
    ch = chat(SENTINEL, max_completion_tokens=1)
    rs = responses(SENTINEL, max_output_tokens=1, stream=True)
    yield "unknown_model", CHAT, dict(ch, model=SENTINEL), 404, "model_not_found"
    yield "unknown_model_get", "/v1/models/" + SENTINEL, None, 404, "model_not_found"
    yield "bad_json", CHAT, ('{"model":"' + SENTINEL + '",').encode()
    yield "duplicate_key", RESP, b'{"input":"x","input":"y","max_output_tokens":1}'
    yield (
        "context",
        RAW,
        dict(raw, prompt=[0], max_tokens=CAP, stream=True),
        400,
        "context_length_exceeded",
    )
    for base, path, cases in [
        (
            raw,
            RAW,
            {
                "id_negative": {"prompt": [-1]},
                "id_overflow": {"prompt": [202048]},
                "batch": {"prompt": ["a", "b"]},
                "echo": {"echo": True},
                "boolean_logprobs": {"logprobs": True},
                "empty_stop": {"stop": [""]},
            },
        ),
        (
            ch,
            CHAT,
            {
                "chat_effort": {"reasoning_effort": "none"},
                "top_without_logprobs": {"top_logprobs": 2},
                "top_too_large": {"logprobs": True, "top_logprobs": 21},
                "empty_salt": {"cache_salt": ""},
                "cache_type": {"cache_prompt": 1},
                "n_candidates": {"n": 2},
                "unknown_field": {SENTINEL: True},
                "bad_choice": {"tools": [], "tool_choice": "required"},
                "strict_schema": {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"strict": True, "name": "x", "schema": {"type": "object"}},
                    }
                },
                "unknown_tool_id": {"messages": [msg("tool", SENTINEL, tool_call_id="a")]},
                "remote_image": {"messages": [msg("user", [image("https://example.invalid/x.png")])]},
                "bad_image": {"messages": [msg("user", [image("data:image/png;base64,%%%")])]},
            },
        ),
        (
            rs,
            RESP,
            {
                "store": {"store": True},
                "previous": {"previous_response_id": SENTINEL},
                "conversation": {"conversation": SENTINEL},
                "background": {"background": True},
                "encrypted_history": {"input": [{"type": "reasoning", "encrypted_content": SENTINEL}]},
                "strict_tool": {"tools": [dict(FUNCTION, strict=True)]},
                "custom_tool": {"tools": [{"type": "custom", "name": "apply_patch"}]},
                "hosted_tool": {"tools": [{"type": "web_search"}]},
                "name_collision": {"tools": [NAMESPACE, dict(FUNCTION, name="ui.screenshot")]},
                "missing_choice": {
                    "tools": [FUNCTION],
                    "tool_choice": {"type": "function", "name": "absent"},
                },
                "unknown_input": {"input": [{"type": "item_reference", "id": SENTINEL}]},
            },
        ),
    ]:
        for label, patch in cases.items():
            yield label, path, {**base, **patch}
    call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"}
    res = {"type": "function_call_output", "call_id": "call_1", "output": SENTINEL}
    for label, history in [
        ("pending_id", [call, call]),
        ("item_as_call_id", [call, dict(res, call_id=call["id"])]),
        ("result_mismatch", [call, dict(res, name="g")]),
        ("duplicate_argument", [dict(call, arguments='{"n":1,"n":2}'), res]),
    ]:
        yield label, RESP, dict(rs, input=history)


class Suite:
    def __init__(self, client):
        self.client = client
        self.ids = set()
        self.report = {"checks": {}, "requests": [], "answers": {}}
        self.step = "setup"

    def run(self, name, test):
        self.step = name
        try:
            test()
            result = {"ok": True}
        except Exception as exc:  # noqa: BLE001 - sanitize unexpected failures too
            # Do not print exceptions, bodies, stack locals or generated strings.
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            result = {
                "ok": False,
                "step": self.step,
                "line": tb.tb_lineno,
                "failure": str(exc) if isinstance(exc, Violation) else type(exc).__name__,
            }
        self.report["checks"][name] = result
        print(json.dumps({"check": name, **result}), flush=True)
        return result["ok"]

    def note(self, name, reply):
        check(reply.id not in self.ids, "response id reused across requests")
        self.ids.add(reply.id)
        metrics = {k: round(reply.timings[k], 3) for k in ("ttft_ms", "queue_ms") if k in reply.timings}
        self.report["requests"].append(
            dict(
                case=name,
                input=reply.n,
                output=reply.generated,
                cached=reply.cached,
                finish=reply.finish,
                **metrics,
            )
        )
        return reply

    def ask(self, name, path, body, sse=False):
        self.step = name
        return self.note(name, self.client.request(path, stream(path, body) if sse else body))

    def pair(self, name, path, body):
        """Compare a JSON miss and an exact SSE hit. Also require a cache-disabled baseline."""
        cold = self.ask(name + ".off", path, dict(body, cache_prompt=False))
        first = self.ask(name + ".miss", path, body)
        cold.same(first)
        check(first.cached == 0, "cache hit after disabled request")
        hit = self.ask(name + ".hit", path, body, True)
        first.same(hit)
        check(hit.cached == hit.n, "expected a full cache hit")
        return hit

    def ability(self, name, correct):
        self.report["answers"][name] = bool(correct)
        print(json.dumps({"answer": name, "exact": bool(correct)}), flush=True)

    def answer(self, name, reply, expected):
        done = reply.finish in ("completed", "stop")
        if isinstance(reply.output, list):
            done = done and not any(i["type"] == "function_call" for i in reply.output)
        self.ability(name, done and reply.answer.strip() == expected)

    def slots(self):
        (slot,) = self.client.request("/slots")
        return slot["is_processing"], slot["queued"]

    def ready(self):
        api = self.client.request
        check(api("/health", auth=False) == {"status": "ok"}, "not ready")
        check(api("/props")["default_generation_settings"]["n_ctx"] == CAP, "wrong context length")
        models = api("/v1/models")
        expected = [BASE, SP]
        if os.getenv("KOTOWARI_TEST_DUAL") == "1":
            expected.extend(["glimmer", "glimmer-sp"])
        check(
            models["object"] == "list" and [m["id"] for m in models["data"]] == expected,
            "wrong model aliases",
        )
        for model in models["data"]:
            check(
                model["object"] == "model" and api("/v1/models/" + model["id"]) == model,
                "model detail disagrees with list",
            )
        check(self.slots() == (False, 0), "expected a dedicated idle slot")

    def completions(self):
        single = dict(code(), prompt="A中🌍", max_tokens=2, logprobs=1)
        u = self.pair("unicode", RAW, single)
        check(u.logs and u.logs["text_offset"][0] == 3, "missing Unicode offset probe")
        body = dict(code(), max_tokens=24)
        full = self.pair("code", RAW, body)
        self.ask("singleton", RAW, dict(body, prompt=[body["prompt"]])).same(full)
        # Choose an observed, whole-token stop that spans two consecutive tokens.
        tokens = full.logs["tokens"]
        legacy = dict(body, n_probs=body["logprobs"])
        del legacy["logprobs"]
        old = self.pair("legacy", RAW, legacy)
        entries = old.logs["content"][: len(tokens)]
        check(
            old.answer == full.answer
            and old.finish == full.finish
            and old.generated == full.generated
            and [t["token"] for t in entries] == tokens
            and [t["logprob"] for t in entries] == full.logs["token_logprobs"],
            "legacy and standard probabilities disagree",
        )
        for i in range(1, len(tokens) - 1):
            prefix, stop = "".join(tokens[:i]), "".join(tokens[i : i + 2])
            if prefix and stop and full.answer.find(stop) == len(prefix) and full.answer.startswith(prefix):
                break
        else:
            raise Violation("no unambiguous cross-token stop observed")
        stopped = self.pair("stop", RAW, dict(body, stop=[stop]))
        check(stopped.answer == prefix and stopped.finish == "stop", "stop leaked or cut wrongly")
        check(stopped.logs["tokens"] == tokens[:i], "probabilities leaked stopped tokens")

    def cache(self):
        # For this raw length the cold plan ends at 128, 256 and 512. Editing
        # position 311 permits a restore at exactly 256, never at the old tail.
        ids = [32 + i % 26 for i in range(512)]
        edited = ids.copy()
        edited[311] += 1
        a = dict(code(), prompt=ids, cache_salt="suite", prompt_cache_key="prefix")
        b, sp = dict(a, prompt=edited), dict(a, model=SP)
        sampled = dict(
            a,
            spec="dflash",
            top_k=8,
            temperature=0.7,
            seed=394,
            frequency_penalty=0.5,
            presence_penalty=0.2,
        )
        cases = {"base": a, "edit": b, "sp": sp, "sample": sampled}
        refs = {k: self.ask(k + ".cold", RAW, dict(v, cache_prompt=False)) for k, v in cases.items()}
        check(
            refs["base"].logs and refs["sp"].logs and refs["base"].logs != refs["sp"].logs,
            "SP and base probability probes indistinguishable",
        )
        for name, ref, body, expected in [
            ("base.fill", "base", a, 0),
            ("base.batch", "base", dict(a, prompt=[ids]), 512),
            ("edit", "edit", b, 256),
            ("undo", "base", a, 256),
            ("sample.changed", "sample", sampled, 512),
            ("sample.reseed", "sample", sampled, 512),
            ("base.restore", "base", a, 512),
            ("sp.switch", "sp", sp, 0),
            ("sp.repeat", "sp", sp, 512),
            ("base.switch", "base", a, 0),
            ("salt", "base", dict(a, cache_salt="different"), 0),
            ("key", "base", dict(a, cache_salt="different", prompt_cache_key="branch"), 0),
        ]:
            sample = self.ask(name, RAW, body, True)
            check(sample.n == 512 and sample.cached == expected, "wrong raw prefix checkpoint")
            refs[ref].same(sample)

    def client_turns(self, path):
        codex = path == RESP
        label = "codex" if codex else "opencode"
        question = "What is 17 + 25? Reply only with the integer. Do not use a tool."
        instructions = "You are a calculator. Answer with just the resulting digits."
        common = {
            "prompt_cache_key": "thread",
            "cache_salt": "client",
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "store": False,
        }
        if codex:
            body = responses(
                question,
                **common,
                instructions=instructions,
                tools=[NAMESPACE],
                client_metadata={"client": "codex"},
                text={"format": {"type": "text"}},
            )
        else:
            body = chat(question, **common, tools=[], logprobs=True, top_logprobs=3)
            body["messages"].insert(0, msg("developer", instructions))
        hit = self.pair(label, path, body)
        self.answer(label, hit, "42")
        # Derive a stop string exclusively from the in-memory reasoning channel.
        # An endpoint scanning hidden text would terminate before the answer.
        if hit.reasoning and hit.reasoning[:32] not in hit.answer:
            hidden = self.ask(label + ".hidden_stop", path, dict(body, stop=hit.reasoning[:32]), True)
            hit.same(hidden)
            self.ability(label + ".reasoning_observed", True)
        else:
            self.ability(label + ".reasoning_observed", False)
        key = "input" if codex else "messages"
        more = hit.output if codex else [hit.output]
        follow = msg("user", "Add 11 to that result. Reply only with the integer.")
        body[key] = body[key] + more + [follow]
        warm = self.ask(label + ".appended", path, body, True)
        check(0 < warm.cached <= hit.n < warm.n, "invalid appended-turn prefix")
        cold = self.ask(label + ".appended.off", path, dict(body, cache_prompt=False))
        warm.same(cold)
        self.answer(label + ".appended", warm, "53")

    def replay(self):
        # Same history sent through the two clients' alternate reasoning fields.
        start, end = msg("user", "Return 7."), msg("user", "Add 8. Reply with digits only.")
        history = [start, msg("assistant", "7", reasoning_text="Checked."), end]
        body = chat("", messages=history, cache_salt="history", tools=[])
        baseline = self.ask("history.chat", CHAT, body)
        self.answer("history.chat", baseline, "15")
        history[1] = msg("assistant", "7", reasoning="Checked.")
        second = self.ask("history.alias", CHAT, body, True)
        baseline.same(second)
        check(second.cached == second.n, "reasoning aliases differ")
        item = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checked."}]}
        rs = responses("", input=[start, item, msg("assistant", "7"), end], cache_salt="summary")
        baseline = self.ask("history.summary", RESP, rs)
        item.update(
            content=[{"type": "reasoning_text", "text": "Checked."}],
            summary=[{"type": "summary_text", "text": "Ignored duplicate."}],
        )
        second = self.ask("history.native", RESP, rs, True)
        baseline.same(second)
        check(second.cached == second.n, "duplicate reasoning representations")

    def incomplete(self):
        for path, key, name, expected in [
            (RESP, "max_output_tokens", "responses", "incomplete"),
            (CHAT, "max_completion_tokens", "chat", "length"),
        ]:
            for limit in (1, 8):
                body = {**forced(path), key: limit}
                if path == CHAT:
                    body["max_tokens"] = 160  # new field must take precedence
                reply = self.pair(name + ".cut" + str(limit), path, body)
                check(reply.finish == expected and not reply.answer, "tool cutoff exposed content")
                calls = (
                    [item for item in reply.output if item["type"] == "function_call"]
                    if path == RESP
                    else reply.output.get("tool_calls", [])
                )
                if limit == 1:
                    check(not calls, "partial recipient became a tool")
                else:
                    check(len(calls) == 1, "partial tool not observed")
                    fn = calls[0] if path == RESP else calls[0]["function"]
                    check(fn["arguments"].strip() != "{}", "fabricated empty arguments")

    def text_tool(self, path):
        """Retain the same tool definitions through a real stateless cache extension."""
        label = "codex.read" if path == RESP else "opencode.read"
        task = "Read build.txt with read_file. After reading it, reply only with the build number."
        tool = {
            "name": "read_file",
            "description": "Return the text of the requested file.",
            "strict": False,
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
        choice = {"type": "function", "name": "read_file"}
        if path == RESP:
            body = responses(task, tools=[{"type": "function", **tool}], tool_choice=choice)
        else:
            body = chat(
                task,
                tools=[{"type": "function", "function": tool}],
                tool_choice={"type": "function", "function": {"name": "read_file"}},
            )
        body.update(parallel_tool_calls=False, prompt_cache_key=label, cache_salt="editor")
        call = self.ask(label, path, body, True)
        if call.finish in ("length", "incomplete"):
            self.ability(label + ".argument", False)
            return
        # Always return a synthetic file. Never resolve the generated path.
        data = "build = 9137"
        if path == RESP:
            (fn,) = [i for i in call.output if i["type"] == "function_call"]
            body["input"] += call.output + [
                {"type": "function_call_output", "call_id": fn["call_id"], "output": data}
            ]
        else:
            (item,) = call.output["tool_calls"]
            fn = item["function"]
            body["messages"] += [call.output, msg("tool", data, tool_call_id=item["id"])]
        check(fn["name"] == "read_file", "wrong forced editor tool")
        self.ability(label + ".argument", decode(fn["arguments"]) == {"path": "build.txt"})
        body["tool_choice"] = "auto"
        warm = self.ask(label + ".reply", path, body, True)
        check(0 < warm.cached <= call.n < warm.n, "invalid appended tool-result cache prefix")
        warm.same(self.ask(label + ".off", path, dict(body, cache_prompt=False)))
        self.answer(label + ".reply", warm, "9137")

    def tool_turn(self, path, namespace=False):
        codex = path == RESP
        label = "namespace" if namespace else ("responses.tool" if codex else "chat.tool")
        body = forced(path, namespace)
        result = self.pair(label, path, body)
        if result.finish in ("incomplete", "length"):
            self.ability(label + ".argument", False)
            return
        body.pop("stop")
        png = screenshot(7429)
        if codex:
            (call,) = [i for i in result.output if i["type"] == "function_call"]
            check(
                result.finish == "completed" and call.get("namespace") == ("ui" if namespace else None),
                "wrong namespace or incomplete call",
            )
            fn = call
            parts = [
                input_text("Screen 007"),
                {"type": "input_image", "image_url": png, "detail": "high"},
                input_text("End of screenshot. Return just the function's integer."),
            ]
            body["input"] += result.output + [
                {"type": "function_call_output", "call_id": call["call_id"], "output": parts}
            ]
            body["tool_choice"] = "none"
        else:
            (call,) = result.output["tool_calls"]
            check(result.finish == "tool_calls", "expected tool_calls finish")
            fn = call["function"]
            # OpenCode can move attachments to the next user message and
            # send an empty list of currently enabled tools.
            body.update(tools=[], tool_choice="auto")
            body["messages"] += [
                result.output,
                msg("tool", "Screen 007", tool_call_id=call["id"]),
                msg(
                    "user",
                    [
                        image(png),
                        {"type": "text", "text": "Return only the integer from this screenshot."},
                    ],
                ),
            ]
        check(fn["name"] == TOOL["name"], "forced function name changed")
        self.ability(label + ".argument", decode(fn["arguments"]) == {"code": "007"})
        replay = self.pair(label + ".reply", path, body)
        self.answer(label + ".reply", replay, "7429")
        if not codex:
            body["messages"][-2:] = [
                msg(
                    "tool",
                    [{"type": "text", "text": "Screen 007"}, image(png)],
                    tool_call_id=call["id"],
                )
            ]
            inline = self.pair("chat.inline_tool", CHAT, body)
            self.answer("chat.inline_tool", inline, "7429")

    def vision(self):
        images = {k: image(screenshot(v)) for k, v in [("A", 7429), ("B", 1234)]}
        question = "What integer does the FIRST pictured function return? Reply only with the integer."

        def prompt(order):
            return chat(
                [{"type": "text", "text": question}, *(images[k] for k in order)],
                cache_salt="vision",
                prompt_cache_key="same",
                logprobs=True,
                top_logprobs=2,
            )

        # Acquire all independent references before starting the A,A,B,A chain.
        refs = {}
        for order in ("A", "B", "AB", "BA"):
            cold = self.ask("vision.off." + order, CHAT, dict(prompt(order), cache_prompt=False))
            self.answer("vision." + order, cold, "7429" if order[0] == "A" else "1234")
            refs[order] = cold
        check(
            refs["A"].n == refs["B"].n
            and refs["AB"].n == refs["BA"].n
            and refs["AB"].n - refs["A"].n >= 110,
            "image expansion or grid mismatch",
        )
        prev = None
        for i, order in enumerate(("A", "A", "B", "A", "AB", "AB", "BA")):
            hit = self.ask("vision." + str(i) + "." + order, CHAT, prompt(order), True)
            hit.same(refs[order])
            if prev is None:
                check(hit.cached == 0, "first image not cold")
            elif prev == order:
                check(hit.cached == hit.n, "same image cache miss")
            elif prev[0] != order[0]:
                # Images are last. The first patch is followed by 108 patches
                # incl. itself, an end token, any additional images and at least
                # the end-of-turn, start and assistant tokens.
                check(
                    hit.cached <= hit.n - 108 - 1 - 110 * (len(order) - 1) - 3,
                    "reuse crossed changed visual positions",
                )
            else:
                check(0 < hit.cached < refs[prev].n, "bad appended image checkpoint")
            prev = order
        sp = dict(prompt("BA"), model=SP)
        switched = self.ask("vision.sp.switch", CHAT, sp)
        check(switched.cached == 0, "image cache crossed aliases")
        switched.same(self.ask("vision.sp.cold", CHAT, dict(sp, cache_prompt=False), True))
        self.answer("vision.sp", switched, "1234")
        self.step = "vision.invalid"
        rejected(self.client, CHAT, chat([image(screenshot(7429), "low")], max_completion_tokens=1))
        # Cross the context boundary by one *expanded* position, without a
        # million-token inference. The request must fail before stream headers.
        overflow = dict(prompt("A"), max_completion_tokens=CAP - refs["A"].n + 1, stream=True)
        rejected(self.client, CHAT, overflow, 400, "context_length_exceeded")

    def video(self):
        a, b = screenshot(7429), screenshot(1234)

        def clip(first, last, model=BASE):
            return chat(
                [
                    {"type": "video", "video": [first, first, last, last], "fps": 2},
                    {
                        "type": "text",
                        "text": (
                            "At the END of this video, what integer does the function return? "
                            "Reply only with the integer."
                        ),
                    },
                ],
                model=model,
                cache_salt="video",
                logprobs=True,
                top_logprobs=2,
            )

        original = self.pair("video.ab", CHAT, clip(a, b))
        self.answer("video.ab", original, "1234")
        changed = self.ask("video.aa", CHAT, clip(a, a))
        check(
            original.n == changed.n and 108 <= changed.cached < changed.n - 108,
            "video edit failed to retain only the unchanged first group",
        )
        changed.same(self.ask("video.aa.off", CHAT, dict(clip(a, a), cache_prompt=False), True))
        self.answer("video.aa", changed, "7429")
        switched = self.pair("video.ba.sp", CHAT, clip(b, a, SP))
        self.answer("video.ba.sp", switched, "7429")
        for part in (
            {"type": "video", "video": []},
            {"type": "video", "video": [a, b], "fps": 0},
            {"type": "video", "video": [a, "data:image/png;base64,AA=="]},
            {"type": "video", "video": [a, b], "num_frames": 1},
        ):
            rejected(self.client, CHAT, chat([part]))

    def scheduling(self):
        def wait_slots(busy, queued):
            until = time.monotonic() + 5
            while self.slots() != (busy, queued):
                check(time.monotonic() < until, "slot state did not match queue")
                time.sleep(0.01)

        refs = {m: self.ask("queue.off." + m, RAW, dict(code(m), cache_prompt=False)) for m in (BASE, SP)}
        # Read the initial role frame (sent before text prefill) then fill
        # admission, disconnect a queued client and cancel the active stream.
        body = stream(CHAT, chat("log item 123\n" * 4096 + "Count to 999.", max_completion_tokens=512))
        self.step = "queue.prefill"
        with ExitStack() as stack:
            with self.client.send(CHAT, body) as active, active.getresponse() as res:
                check(res.status == 200, "prefill stream rejected")
                _, data = next(events(res))
                start = decode(data)
                check(start["choices"][0]["delta"]["role"] == "assistant", "missing role")
                check(start["id"] not in self.ids, "repeated aborted stream id")
                self.ids.add(start["id"])
                queue = []
                for model in (BASE, BASE, SP, SP, BASE, BASE):
                    conn = stack.enter_context(self.client.send(RAW, code(model)))
                    queue.append((model, conn))
                    wait_slots(True, len(queue))
                with self.client.send(RAW, code(SP)):
                    wait_slots(True, 7)
                    rejected(self.client, RAW, code(), 429, "queue_full")
                wait_slots(True, 6)
            previous = None
            for i, (model, conn) in enumerate(queue):
                self.step = f"queue.{i}"
                with conn.getresponse() as res:
                    reply = self.note(self.step, parse(res, RAW, code(model)))
                reply.same(refs[model])
                check(reply.cached == (reply.n if previous == model else 0), "unexpected FIFO reuse")
                check(reply.timings["queue_ms"] > 0, "queued request reported no wait")
                previous = model
        self.step = "queue.abort_decode"
        body = stream(RAW, dict(code(), max_tokens=512, cache_prompt=False))
        with self.client.send(RAW, body) as conn, conn.getresponse() as res:
            check(res.status == 200, "decode stream rejected")
            _, data = next(events(res))
            first = decode(data)
            check(
                first["choices"][0]["text"] and first["choices"][0]["finish_reason"] is None,
                "no generated delta before disconnect",
            )
            check(first["id"] not in self.ids, "repeated aborted stream id")
            self.ids.add(first["id"])
        for model in (SP, BASE):
            self.ask("recovery." + model, RAW, code(model)).same(refs[model])
        wait_slots(False, 0)


def run(client, selected):
    s = Suite(client)
    s.report["selected"] = selected
    if s.run("ready", s.ready):
        if "errors" in selected:
            s.run(
                "unauthenticated",
                lambda: rejected(client, "/v1/models", None, 401, "invalid_api_key", auth=False),
            )
            for name, *args in invalid_cases():
                s.run("reject." + name, lambda args=args: rejected(client, *args))
        tests = {
            "completions": s.completions,
            "cache": s.cache,
            "opencode": lambda: s.client_turns(CHAT),
            "codex": lambda: s.client_turns(RESP),
            "replay": s.replay,
            "incomplete": s.incomplete,
            "vision": s.vision,
            "video": s.video,
            "scheduling": s.scheduling,
        }
        for section, test in tests.items():
            if section in selected:
                s.run(section, test)
        if "tools" in selected:
            s.run("opencode.read", lambda: s.text_tool(CHAT))
            s.run("codex.read", lambda: s.text_tool(RESP))
            s.run("chat.tool", lambda: s.tool_turn(CHAT))
            s.run("responses.tool", lambda: s.tool_turn(RESP))
            s.run("namespace.tool", lambda: s.tool_turn(RESP, True))
        s.run("after", s.ready)
    s.report["checks_ok"] = all(v["ok"] for v in s.report["checks"].values())
    answers = s.report["answers"]
    s.report["answers_ok"] = all(answers.values()) if answers else None
    return s.report


SECTIONS = [
    "errors",
    "completions",
    "cache",
    "opencode",
    "codex",
    "replay",
    "incomplete",
    "vision",
    "video",
    "scheduling",
    "tools",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--only", nargs="+", choices=SECTIONS, default=SECTIONS)
    args = ap.parse_args()
    try:
        client = Client(args.url, args.key_file.read_bytes().strip(), args.timeout)
        with args.out.open("x", encoding="utf-8") as out:
            report = run(client, args.only)
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    except FileExistsError:
        ap.error("result path already exists, use a fresh path")
    except (ValueError, Violation, OSError):
        ap.error("check local URL, temporary key file and fresh output path")
    print(json.dumps({k: report[k] for k in ("checks_ok", "answers_ok")}))
    return int(not report["checks_ok"]) + 2 * int(report["answers_ok"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
