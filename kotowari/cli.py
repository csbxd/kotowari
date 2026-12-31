import argparse
import array
import datetime
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .paths import MODEL, PROJECT, TOKENIZER


def fail(reason):
    raise ValueError(reason)


def encode(tok, prompt, raw, effort):
    if raw:
        return tok.encode(prompt).ids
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
    text = env.from_string(template).render(
        messages=[{"role": "user", "content": prompt}],
        bos_token="<|begin_of_text|>",
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    return tok.encode(text, add_special_tokens=False).ids


def main():
    ap = argparse.ArgumentParser(description="kotowari · Muse Glimmer greedy text inference, TP2")
    inp = ap.add_mutually_exclusive_group()
    inp.add_argument("prompt", nargs="?")
    inp.add_argument("--file", type=Path)
    inp.add_argument(
        "--interactive",
        action="store_true",
        help="Reuse resident weights for independent prompts, one per line.",
    )
    ap.add_argument(
        "--raw", action="store_true", help="Complete the prompt with BOS, without the chat template."
    )
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--spec", choices=["off", "lookup", "dflash"], default="dflash")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="low")
    ap.add_argument("--chunk", type=int, default=8192, choices=[4096, 6144, 8192])
    ap.add_argument(
        "--width",
        type=int,
        choices=range(2, 17),
        help="DFlash verification width including the anchor. Defaults to 14 for short raw completions and 8 otherwise.",
    )
    args = ap.parse_args()
    if not (1 <= args.max_new < 1048576):
        ap.error("invalid generation length")

    def requests():
        if args.interactive:
            yield from sys.stdin
        elif args.file:
            yield args.file.read_text()
        elif args.prompt is not None:
            yield args.prompt
        else:
            yield sys.stdin.read()

    tok = Tokenizer.from_file(TOKENIZER)
    proc = None
    try:
        for prompt in requests():
            ids = encode(tok, prompt, args.raw, args.effort)
            print("input tokens", len(ids), file=sys.stderr)
            if len(ids) + args.max_new > 1048576:
                ap.error("prompt plus generation exceeds 1048576 tokens, no truncation performed")
            if proc is None:
                proc = subprocess.Popen(
                    [
                        str(PROJECT / "build/kotowari"),
                        "1048576",
                        str(args.chunk),
                        "0",
                        "1",
                        str(int(args.spec == "dflash")),
                    ],
                    cwd=PROJECT,
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                if proc.stdout.readline().strip() != "ready":
                    raise SystemExit("loading failed")
            if args.spec == "dflash":
                width = args.width or int(
                    os.environ.get("DRAFT_WIDTH", 14 if args.raw and len(ids) < 65536 else 8)
                )
                if not 2 <= width <= 16:
                    ap.error("DRAFT_WIDTH must be between 2 and 16")
                print("WIDTH", width, 0, 0, "-", file=proc.stdin, flush=True)
            with tempfile.NamedTemporaryFile(dir=PROJECT / "build") as f:
                array.array("i", ids).tofile(f)
                f.flush()
                print(
                    Path(f.name).relative_to(PROJECT),
                    args.max_new,
                    int(args.spec != "off"),
                    1,
                    "-",
                    file=proc.stdin,
                    flush=True,
                )
                generated = []
                for line in proc.stdout:
                    if line.startswith("id "):
                        generated.append(int(line[3:]))
                    elif line.strip() == "done":
                        break
                else:
                    raise SystemExit("generation failed")
                if args.raw:
                    answer = tok.decode(generated, skip_special_tokens=True)
                else:
                    text = tok.decode(generated, skip_special_tokens=False)
                    tag = " to=user<|message|>"
                    if tag not in text:
                        raise SystemExit(
                            "no final answer within generation budget, try a larger --max-new"
                        )
                    answer = text.rsplit(tag, 1)[-1].split("<|eot|>")[0].split("<|end_of_text|>")[0]
                print(answer, flush=True)
    finally:
        if proc:
            proc.stdin.close()
            if proc.poll() is None and sys.exc_info()[0]:
                proc.terminate()
            proc.wait()


if __name__ == "__main__":
    main()
