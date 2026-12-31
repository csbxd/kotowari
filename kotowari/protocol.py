"""OpenAI request contract and an incremental Muse recipient / ATEM decoder."""

import datetime
import html
import json
import math
import re
import uuid

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .media import image_input
from .paths import MODEL, TOKENIZER
from .slot import CAP, MODELS, VOCAB, Prompt

NAME = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")
PARAM = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.DOTALL)


def fail(reason):
    raise ValueError(reason)


def serialize(x, **kwargs):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, **kwargs)


def validate(body, default_spec):
    if not isinstance(body, dict):
        fail("expected a JSON object")
    body.setdefault("model", MODELS[0])
    if body["model"] not in MODELS:
        fail("unknown model")
    if "max_completion_tokens" in body:
        body["max_tokens"] = body["max_completion_tokens"]
    for name, lo, hi in (
        ("temperature", 0, 2),
        ("top_p", 0, 1),
        ("min_p", 0, 1),
        ("presence_penalty", -2, 2),
        ("frequency_penalty", -2, 2),
    ):
        if name not in body:
            continue
        x = body[name]
        if type(x) not in (float, int) or not lo <= x <= hi or not math.isfinite(x):
            fail("invalid " + name)
    for name, lo, hi in (
        ("top_k", 0, VOCAB),
        ("n_probs", 0, 20),
        ("seed", -(1 << 63), (1 << 64) - 1),
        ("max_tokens", 1, CAP),
        ("n", 1, 1),
    ):
        if name in body and body[name] is not None:
            if type(body[name]) is not int or not lo <= body[name] <= hi:
                fail("invalid " + name)
        elif name in body:
            body.pop(name)
    if body.setdefault("spec", default_spec) not in ("off", "dflash"):
        fail("invalid spec")
    for name in ("cache_prompt", "stream"):
        if name in body and type(body[name]) is not bool:
            fail("invalid " + name)
    if not isinstance(body.get("stream_options") or {}, dict):
        fail("invalid stream_options")
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if (
        not isinstance(stop, list)
        or len(stop) > 32
        or not all(isinstance(x, str) and 0 < len(x) <= 1024 for x in stop)
    ):
        fail("invalid stop")
    body["stop"] = stop


def function_name(f):
    name = f.get("name")
    if not isinstance(name, str) or not NAME.fullmatch(name) or name in ("self", "user", "commentary"):
        fail("invalid function name")
    return name


class Renderer:
    def __init__(self):
        self.tok = Tokenizer.from_file(TOKENIZER)
        template = (
            (MODEL / "chat_template.jinja")
            .read_text()
            .replace("{%- generation %}", "")
            .replace("{%- endgeneration %}", "")
        )
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals.update(
            raise_exception=fail, strftime_now=lambda fmt: datetime.datetime.now().strftime(fmt)
        )
        env.filters["tojson"] = serialize
        self.template = env.from_string(template)

    def prepare(self, body, chat, scale, spec):
        validate(body, spec)
        images = []
        schemas = {}
        forced = []
        if not chat:
            prompt = body.get("prompt")
            if isinstance(prompt, str):
                ids = self.tok.encode(prompt).ids
            elif (
                isinstance(prompt, list)
                and prompt
                and all(type(i) is int and 0 <= i < VOCAB for i in prompt)
            ):
                ids = prompt
            else:
                fail("prompt must be a string or token array")
        else:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                fail("messages required")
            for m in messages:
                if not isinstance(m, dict) or m.get("role") not in (
                    "system",
                    "developer",
                    "user",
                    "assistant",
                    "tool",
                ):
                    fail("invalid role")
                content = m.get("content")
                if isinstance(content, list):
                    for part in content:
                        if part.get("type") in ("image_url", "input_image", "image"):
                            if len(images) >= 16:
                                fail("at most 16 images")
                            images.append(image_input(part.get("image_url", part.get("url"))))
                        elif part.get("type") not in (
                            "input_text",
                            "text",
                            "output_text",
                        ) or not isinstance(part.get("text"), str):
                            fail("unsupported content part")
                elif content is not None and not isinstance(content, str):
                    fail("invalid content")
                for call in m.get("tool_calls") or []:
                    fn = call["function"]
                    function_name(fn)
                    args = fn.get("arguments")
                    if args is None or (isinstance(args, str) and not args.strip()):
                        fn["arguments"] = {}
                    elif isinstance(args, str):
                        fn["arguments"] = json.loads(args)
                    if not isinstance(fn.get("arguments"), dict):
                        fail("arguments must be a JSON object")
            choice = body.get("tool_choice", "auto")
            tools = [] if choice == "none" else body.get("tools") or []
            if not isinstance(tools, list):
                fail("invalid tools")
            for tool in tools:
                if tool.get("type") != "function":
                    fail("expected a function tool")
                fn = tool["function"]
                name = function_name(fn)
                if name in schemas:
                    fail("duplicate function")
                params = fn.get("parameters") or {}
                if not isinstance(params, dict):
                    fail("invalid parameters")
                schemas[name] = params.get("properties") or {}
                if not isinstance(schemas[name], dict):
                    fail("invalid properties")
            if isinstance(choice, dict):
                name = function_name(choice["function"])
                if choice.get("type") != "function" or name not in schemas:
                    fail("unknown tool_choice")
                forced = [name]
            elif choice == "required":
                if not schemas:
                    fail("tool_choice requires tools")
                forced = list(schemas)
            elif choice not in ("auto", "none", None):
                fail("invalid tool_choice")
            text = self.template.render(
                messages=messages,
                tools=tools,
                bos_token="<|begin_of_text|>",
                reasoning_effort=body.get("reasoning_effort") or "xhigh",
                add_generation_prompt=True,
                response_format=body.get("response_format"),
            )
            raw = self.tok.encode(text, add_special_tokens=False).ids
            if raw.count(200092) != len(images):
                fail("unmatched image placeholder")
            ids = []
            idx = 0
            for token in raw:
                if token != 200092:
                    ids.append(token)
                    continue
                im = images[idx]
                idx += 1
                im.start = len(ids) + 1
                ids.extend([200080] + [200092] * im.count + [200081])
        variant = int(body["model"] == MODELS[1])
        body.setdefault("max_tokens", min(32768, CAP - len(ids)))
        if not ids or body["max_tokens"] < 1 or len(ids) + body["max_tokens"] > CAP:
            fail("prompt plus output exceeds 1048576 tokens")
        return (
            Prompt(np.array(ids, dtype="<i4"), images, (variant, scale if variant else 0)),
            schemas,
            forced,
        )

    async def constrain(self, slot, n, names, check):
        # Only a forced tool header is constrained. Choose among legal branches
        # by target logits at each token, without modifying the serialized template.
        seqs = [
            self.tok.encode(" to=" + name + "<|message|>", add_special_tokens=False).ids
            for name in names
        ]
        while seqs[0]:
            check()
            allowed = sorted({s[0] for s in seqs})
            if len(allowed) > 1:
                scores = np.frombuffer(await slot.rpc("scores", read=4 * VOCAB), dtype="<f4")
                token = max(allowed, key=lambda i: scores[i])
            else:
                token = allowed[0]
            yield token
            await slot.rpc("forward", n, 1, 1, data=np.array([token], dtype="<i4").tobytes())
            n += 1
            seqs = [s[1:] for s in seqs if s[0] == token]


def schema_types(schema):
    if not isinstance(schema, dict):
        return set()
    types = set()
    kind = schema.get("type")
    if isinstance(kind, str):
        types.add(kind)
    elif isinstance(kind, list):
        types.update(t for t in kind if isinstance(t, str))
    for key in ("anyOf", "oneOf"):
        for branch in schema.get(key) or ():
            types.update(schema_types(branch))
    return types


def convert(value, schema):
    types = schema_types(schema)
    if "string" in types:
        if value == "null" and "null" in types:
            return None
        return value
    try:
        return json.loads(value, parse_constant=fail)
    except (ValueError, RecursionError):
        return value


class Channels:
    def __init__(self, tok, chat, schemas, stops):
        self.tok, self.chat, self.schemas, self.stops = tok, chat, schemas, stops
        self.decoder = DecodeStream(skip_special_tokens=False)
        self.channel = None if chat else "text"
        self.header = ""
        self.pending = ""
        self.body = ""
        self.calls = []
        self.done = None
        self.values = {"reasoning_content": [], "content": [], "text": []}

    def fragment(self, s):
        call = self.calls[-1]["function"]
        call["arguments"] += s
        return {"tool_calls": [{"index": len(self.calls) - 1, "function": {"arguments": s}}]}

    def emit(self, text):
        if not text:
            return []
        if self.channel != "tool":
            self.values[self.channel].append(text)
            return [{self.channel: text}]
        self.body += text
        out = []
        if "</atem:parameter>" in self.body:
            name = self.calls[-1]["function"]["name"]
            for m in list(PARAM.finditer(self.body)):
                key = html.unescape(m[1])
                val = convert(m[2], self.schemas.get(name, {}).get(key, {}))
                out.append(
                    self.fragment(("," if self.started else "{") + serialize(key) + ":" + serialize(val))
                )
                self.started = True
                end = m.end()
            if out:
                self.body = self.body[end:]
        return out

    def flush(self):
        out = self.emit(self.pending)
        self.pending = ""
        if self.channel == "tool":
            if self.started:
                out.append(self.fragment("}"))
            else:
                obj = convert(self.body, {})
                out.append(self.fragment(serialize(obj if isinstance(obj, dict) else {})))
        self.channel = None if self.chat else "text"
        self.body = self.header = ""
        return out

    def finish(self, reason="length"):
        out = self.flush()
        self.done = "tool_calls" if self.calls and reason == "stop" else reason
        return out

    def step(self, token):
        if token in (200001, 200008):
            return self.finish("stop")
        if self.chat and token in (200007, 200022):
            return self.flush()
        if self.chat and self.channel is None:
            if token != 200023:
                self.header += self.decoder.step(self.tok, token) or ""
                return []
            match = re.search(r"\bto=([^\s]+)", self.header)
            name = match[1] if match else "user"
            self.header = ""
            if name in ("user", "commentary", "self"):
                self.channel = "reasoning_content" if name == "self" else "content"
                return []
            self.channel = "tool"
            self.started = False
            call = {
                "id": "call_" + uuid.uuid4().hex,
                "type": "function",
                "function": {"name": name, "arguments": ""},
            }
            self.calls.append(call)
            return [
                {"tool_calls": [dict(call, index=len(self.calls) - 1, function=call["function"].copy())]}
            ]
        self.pending += self.decoder.step(self.tok, token) or ""
        if not self.stops or self.channel not in ("content", "text"):
            s, self.pending = self.pending, ""
            return self.emit(s)
        at = min((self.pending.index(s) for s in self.stops if s in self.pending), default=-1)
        if at >= 0:
            self.pending = self.pending[:at]
            return self.finish("stop")
        # Hold back only a suffix that could still become a stop across future tokens.
        cut = len(self.pending)
        for offset in range(len(self.pending)):
            if any(stop.startswith(self.pending[offset:]) for stop in self.stops):
                cut = offset
                break
        s, self.pending = self.pending[:cut], self.pending[cut:]
        return self.emit(s)

    def message(self):
        if not self.chat:
            return {"text": "".join(self.values["text"])}
        msg = {
            "role": "assistant",
            "content": "".join(self.values["content"]) or (None if self.calls else ""),
        }
        if self.values["reasoning_content"]:
            msg["reasoning_content"] = "".join(self.values["reasoning_content"])
        if self.calls:
            msg["tool_calls"] = self.calls
        return {"message": msg}
