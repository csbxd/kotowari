"""Compare the Rust CLI and the release MuseGlimmerProcessor on CPU.

Run in the pinned Transformers environment with the release tokenizer,
processor config and template. No checkpoint weights or endpoint are needed.

python -m checks.compare_render --model MODEL --binary target/release/kotowari
"""

import argparse
import base64
import io
import json
import math
import os
import random
import struct
import subprocess
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

from PIL import Image

DATE = "2026-01-01"


def image(w, h):
    data = io.BytesIO()
    Image.new("RGB", (w, h)).save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def msg(role, content, **extra):
    return {"role": role, "content": content, **extra}


def tool(name, **extra):
    return {"type": "function", "function": {"name": name, **extra}}


def call(call_id, name, args):
    return {"id": call_id, **tool(name, arguments=args)}


def case(label, *messages, **options):
    return label, list(messages), options


def cases():
    hi = msg("user", "hi")
    yield case("defaults", hi)
    for effort in ("low", "medium", "high", "xhigh"):
        yield case(
            effort,
            msg("system", "x<|test|>y\n中🌍"),
            msg("user", "Token <image> <video> \n \\<>\r\n"),
            reasoning_effort=effort,
        )
    yield case(
        "instructions",
        msg("developer", "Reasoning Effort: 42."),
        msg("system", "相\n"),
        msg("user", "空", timestamp="abc\r\n<|eot|>", render_timestamp=True),
        msg("assistant", "hi", reasoning_content="心"),
        msg("user", "next"),
        reasoning_effort="low",
    )
    yield case(
        "recipients",
        msg("system", "Reasoning Effort: 42."),
        msg("developer", "x"),
        msg("user", "x"),
        msg("assistant", "hi", recipient="commentary"),
        msg("assistant", "nested", recipient="self"),
        msg("assistant", "repeat"),
        msg("user", "nested"),
        msg("user", "plus"),
    )

    schema = {
        "type": "object",
        "properties": {
            "b": {
                "type": "array",
                "items": {"type": ["string", "null"]},
                "description": 'hy\n<&.\u2028"😀',
            },
            "a": {"type": "string", "default": "a<|/|>"},
        },
        "required": ["b"],
    }
    tools = [
        tool("mcp:read", description="中文😎 <x>&\\", parameters=schema),
        tool("a-b", parameters=None),
        tool("ping", defer_loading=True),
    ]
    args = {
        "z": " 1 \n text & </a> <image> <|eom|>",
        "a": [True, None, "<|start|>", {"c": -4, "b": "ü"}],
        "items": {"v": True},
        "b": False,
        "n": None,
        "pi": 3.14159265,
        "limits": [-(2**63), 2**64 - 1],
        "n\"&<>'": 1e-5,
        "m": [1e-5, 1.3213456732222234e-5, 1e-6, 1e-4, 1e-3, 4.0, 1e16, 1e15, -0.0, 1e300],
    }
    calls = [call("one", "mcp:read", args), call("two", "a-b", {})]
    response = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    yield case(
        "tools",
        hi,
        msg("assistant", "checking", reasoning_content="wait", tool_calls=calls),
        msg("tool", "ok", tool_call_id="two"),
        msg("tool", "yes", tool_call_id="one"),
        tools=tools,
        response_format=response,
    )
    ping = msg("assistant", None, tool_calls=[call("one", "ping", {})])
    yield case(
        "deferred",
        hi,
        ping,
        msg("tool", "ok", name="ping"),
        tools=tools,
        deferred_render_mode="tool_name_only",
    )
    parts = [
        {"type": "text", "text": "<image>"},
        image(84, 56),
        image(504, 168),
        {"type": "text", "text": "tail"},
    ]
    yield case("images", msg("user", parts))
    yield case("tool-image", hi, ping, msg("tool", [image(28, 28)], name="ping"), tools=[tool("ping")])
    yield case(
        "namespace",
        msg("user", "x"),
        msg("assistant", "hi", tool_calls=[call("t", "ns.ping", {"foo": []})]),
        msg("tool", "ok", tool_call_id="t"),
        tools=[
            {
                "type": "namespace",
                "name": "ns",
                "description": "ns",
                "defer_loading": True,
                "tools": [tool("name"), tool("ping", defer_loading=False)],
            },
            tool("f"),
            {"type": "namespace", "name": "abc", "tools": [tool("search")]},
        ],
    )
    rng = random.Random(19)
    numbers = [struct.unpack(">d", rng.randbytes(8))[0] for _ in range(2000)]
    values = {"n": [x for x in numbers if math.isfinite(x)]}
    yield case(
        "floats",
        msg("user", "x"),
        msg("assistant", "hi", tool_calls=[call("t", "ping", values)]),
        msg("tool", "ok", tool_call_id="t"),
        tools=[tool("ping")],
    )
    yield case(
        "assistant",
        hi,
        msg("assistant", None, reasoning="one"),
        msg("assistant", "ok"),
        msg("assistant", "hi", recipient="x", end_turn=False),
    )


def stress(model):
    """Exercise the release byte-level BPE, metadata escaping and long histories."""
    tokenizer = json.loads((model / "tokenizer.json").read_bytes())
    reserved = [item["content"] for item in tokenizer["added_tokens"]]
    yield case("reserved", msg("user", " ".join(reserved)))
    for i, part in enumerate(["a", " ", "\t", "\r\n", "ß", "界", "́", "🧑🏼‍💻", "??", "''", "12", "🦀"]):
        text = "\n".join(part * n for n in (1, 2, 3, 127, 128, 129, 4095, 4096, 4097))
        yield case(f"repeat-{i}", msg("user", text))
    rng = random.Random(393)
    points = (
        [chr(n) for n in range(256)]
        + list("Ａ漢文กि্ָа𠮷🌍𐐨")
        + [
            "\u200b",
            "\u200d",
            "\u2028",
            "\ufe0f",
            "\ufeff",
            "e\u0301",
            "👩🏽‍🚀",
            "<|start|>",
            "<|patch|>",
            "<|video|>",
            "<image>",
            "<video>",
            " to=self",
        ]
    )
    for i in range(32):
        yield case(f"mixed-{i}", msg("user", "".join(rng.choices(points, k=1024))))
    yield case("near-capacity", msg("user", " let" * 1_048_000))


def wire(messages, options):
    # The native template takes a mapping. OpenAI history sends JSON text.
    messages = deepcopy(messages)
    for message in messages:
        for tc in message.get("tool_calls", []):
            fn = tc["function"]
            fn["arguments"] = json.dumps(fn["arguments"], allow_nan=False) if fn["arguments"] else ""
    return json.dumps({"messages": messages, **options}, allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.getenv("KOTOWARI_MODEL_DIR"))
    parser.add_argument("--binary", type=Path, default=Path("target/release/kotowari"))
    parser.add_argument("--extended", action="store_true", help="include near-1M and Unicode inputs")
    args = parser.parse_args()
    if args.model is None:
        parser.error("set --model or KOTOWARI_MODEL_DIR")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from transformers import AutoProcessor

    tests = list(cases())
    if args.extended:
        tests.extend(stress(Path(args.model)))
    run = subprocess.run(
        [args.binary.resolve(), "render", "--model", args.model, "--date", DATE],
        input="".join(wire(messages, opts) for _, messages, opts in tests),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    total = 0
    rows = run.stdout.rstrip("\n").split("\n")
    for (name, messages, opts), line in zip(tests, rows, strict=True):
        expected = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            current_date=DATE,
            return_dict=True,
            return_tensors="pt",
            **opts,
        )["input_ids"][0].tolist()
        actual = json.loads(line)["ids"]
        for pos, (ref, got) in enumerate(zip_longest(expected, actual)):
            if ref != got:
                raise SystemExit(f"{name} token {pos}, Transformers {ref}, Rust {got}")
        total += len(expected)
    print(f"{len(tests)} prompts, {total} tokens, exact agreement")


if __name__ == "__main__":
    main()
