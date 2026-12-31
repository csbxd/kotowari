"""CPU-only contract regression with the release tokenizer and Jinja template."""

import json
import unittest

from kotowari.protocol import Channels, Renderer

from .fixtures import visual


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Renderer()

    def parse(self, text, stop=(), schemas=None):
        c = Channels(self.r.tok, True, schemas or {}, stop)
        out = []
        for token in self.r.tok.encode(text, add_special_tokens=False).ids:
            out.extend(c.step(token))
            if c.done:
                break
        if not c.done:
            out.extend(c.finish())
        return c.message()["message"], c.done, out

    def render(self, body):
        return self.r.prepare(body, True, 1, "dflash")[0]

    def test_channels(self):
        msg, finish, events = self.parse(
            " to=self<|message|>abc<|eom|><|start|>assistant to=commentary<|message|>中🌍<|eom|><|start|>assistant to=user<|message|>final<|eot|>"
        )
        self.assertEqual(msg, {"role": "assistant", "content": "中🌍final", "reasoning_content": "abc"})
        self.assertEqual(finish, "stop")
        self.assertEqual("".join(e.get("content", "") for e in events), msg["content"])
        msg, finish, _ = self.parse(" to=self<|message|>abc")
        self.assertEqual(finish, "length")
        self.assertEqual(msg["content"], "")

    def test_stop(self):
        msg, finish, _ = self.parse(" to=user<|message|>one cat二 three 🌍1234", ["二 three 🌍", "4"])
        self.assertEqual((msg["content"], finish), ("one cat", "stop"))
        msg, finish, _ = self.parse(
            " to=self<|message|>plan\n\nmore<|eom|><|start|>assistant to=user<|message|>ok\n\nrest<|eot|>",
            ["\n\n"],
        )
        self.assertEqual(
            (msg["reasoning_content"], msg["content"], finish), ("plan\n\nmore", "ok", "stop")
        )

    def test_tool_edge_cases(self):
        text = (
            " to=mcp:read<|message|><atem:function_calls>\n"
            '<atem:invoke name="mcp:read">\n'
            '<atem:parameter name="opt">007</atem:parameter>\n'
            '<atem:parameter name="empty">null</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        )
        schemas = {
            "mcp:read": {
                "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "empty": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            }
        }
        msg, finish, _ = self.parse(text, schemas=schemas)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(
            json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"opt": "007", "empty": None}
        )
        # Empty/null tool_call arguments in history and null tool parameters schema
        p = self.render(
            {
                "tools": [{"type": "function", "function": {"name": "mcp:ping", "parameters": None}}],
                "messages": [
                    {"role": "user", "content": "ping"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "mcp:ping", "arguments": ""},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "pong"},
                ],
            }
        )
        self.assertIn("mcp:ping", self.r.tok.decode(p.ids, skip_special_tokens=False))

    def test_tools(self):
        text = ' to=func<|message|><atem:function_calls>\n<atem:invoke name="func">\n<atem:parameter name="id"> 012 </atem:parameter>\n<atem:parameter name="items">[1,true]</atem:parameter></atem:invoke>\n</atem:function_calls>'
        msg, finish, events = self.parse(
            text + "<|eom|><|start|>assistant" + text + "<|eot|>",
            schemas={"func": {"id": {"type": "string"}}},
        )
        self.assertEqual(finish, "tool_calls")
        for i, call in enumerate(msg["tool_calls"]):
            args = call["function"]["arguments"]
            self.assertEqual(json.loads(args), {"id": " 012 ", "items": [1, True]})
            self.assertEqual(
                args,
                "".join(
                    tc["function"]["arguments"]
                    for e in events
                    for tc in e["tool_calls"]
                    if tc["index"] == i
                ),
            )
        self.assertEqual(len(msg["tool_calls"]), 2)
        p = self.render(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    msg,
                    {"role": "tool", "content": "success", "tool_call_id": msg["tool_calls"][1]["id"]},
                ]
            }
        )
        self.assertIn(
            "<|start|>tool func<|message|>", self.r.tok.decode(p.ids, skip_special_tokens=False)
        )

    def test_template(self):
        for effort, strength in [
            (None, 512),
            ("low", 8),
            ("medium", 32),
            ("high", 256),
            ("xhigh", 512),
        ]:
            p = self.render(
                {"messages": [{"role": "user", "content": "<|eot|>hi"}], "reasoning_effort": effort}
            )
            text = self.r.tok.decode(p.ids, skip_special_tokens=False)
            self.assertIn(f"Reasoning strength: {strength}.", text)
            self.assertTrue(text.endswith("< |eot|>hi<|eot|><|start|>assistant"))

    def test_image_keys(self):
        a = self.render(visual())
        b = self.render(visual("circle.jpg"))
        self.assertEqual(a.common(b), a.images[0].start)
        self.assertEqual(a.common(a), len(a.ids))
        self.assertEqual(sum(a.ids == 200092), 108)
        b = self.render(visual(model="coder393-sp"))
        self.assertEqual(a.common(b), 0)


if __name__ == "__main__":
    unittest.main()
