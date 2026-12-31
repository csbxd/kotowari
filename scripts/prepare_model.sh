#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Install an index only after the corresponding checkpoint passes all checks.
python=${PYTHON:-python3}
"$python" -m tools.index > model.idx.new
mv model.idx.new model.idx
