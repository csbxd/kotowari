"""Run tiny, archived OpenCode inference probes. Persist no session data or raw logs."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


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
    ok = bool(re.search(r"(?<!\d)" + expected + r"(?!\d)", answer))
    print(
        json.dumps(
            {
                "model": model,
                "image": image,
                "returncode": proc.returncode,
                "events": types,
                "expected": expected,
                "correct": ok,
            }
        ),
        flush=True,
    )
    assert proc.returncode == 0 and ok


if __name__ == "__main__":
    run("coder393")
    run("coder393-sp", True)
