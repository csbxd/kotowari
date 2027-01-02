"""Run tiny, archived OpenCode inference probes. Persist no session data or raw logs."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from .model_ids import BASE, OFFICIAL, SP
else:
    from model_ids import BASE, OFFICIAL, SP


def run(model, image=False):
    command = [
        "opencode",
        "run",
        "--standalone",
        "--archived",
        "--format",
        "json",
        "-m",
        os.environ.get("KOTOWARI_PROVIDER", "kotowari") + "/" + model + "#low",
    ]
    if image:
        command += [
            "-f",
            str(Path("tests/code.png").resolve()),
            "--",
            "Read the attached screenshot. Reply only with the integer returned by the function. Do not call tools.",
        ]
    else:
        command += ["Reply only with the number 42. Do not call tools."]
    with tempfile.TemporaryDirectory() as d:
        proc = subprocess.run(
            command, cwd=d, stdin=subprocess.DEVNULL, capture_output=True, timeout=180, check=False
        )
    types = []
    answer = ""
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        kind = event.get("type")
        if kind in ("text", "step_start", "step_finish", "error", "tool_use", "reasoning"):
            types.append(kind)
        if kind == "text":
            answer += event.get("part", {}).get("text", "")
    expected = "7429" if image else "42"
    ok = (
        proc.returncode == 0
        and answer.strip() == expected
        and "error" not in types
        and "tool_use" not in types
        and types.count("step_start") == types.count("step_finish") == 1
    )
    print(
        json.dumps(
            {
                "model": model,
                "image": image,
                "returncode": proc.returncode,
                "events": types,
                "expected": expected,
                "match": "exact_after_strip",
                "correct": ok,
            }
        ),
        flush=True,
    )
    if not ok:
        raise SystemExit("OpenCode response did not match the single-step fixture")


if __name__ == "__main__":
    run(BASE)
    run(SP, True)
    if os.getenv("KOTOWARI_TEST_DUAL") == "1":
        run(OFFICIAL[0])
        run(OFFICIAL[1], True)
