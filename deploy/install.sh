#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

test -x build/kotowari
.venv/bin/python -c 'import aiohttp, tokenizers, jinja2, numpy; from PIL import features; assert features.check("webp") and features.check("jpg")'

# Direct the unit to this checkout. ExecStart paths are relative to WorkingDirectory.
.venv/bin/python - <<'PY'
from pathlib import Path

root = str(Path.cwd())
if any(c in root for c in "\r\n\\") or root != root.strip():
    raise SystemExit("Use a checkout path without line breaks, backslashes or outer whitespace")
unit = Path("deploy/kotowari.service").read_text().replace("%h/src/kotowari", root.replace("%", "%%"))
dest = Path.home() / ".config/systemd/user/kotowari.service"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(unit)
PY
systemctl --user daemon-reload
systemctl --user enable kotowari.service
systemctl --user restart kotowari.service
echo 'Check /health after the worker has loaded its weights and completed startup checks.'
