#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Install an index only after the corresponding checkpoint passes all checks.
python=${PYTHON:-.venv/bin/python}
"$python" -m tools.index > model.idx.new
"$python" -m tools.draft_index > draft.idx.new
"$python" -m tools.assets
mv model.idx.new model.idx
mv draft.idx.new draft.idx
