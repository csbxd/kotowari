#!/usr/bin/env bash
# GPU-free. Install the two pinned wheels (no dependencies required) in
# a separate environment. The FP checker reads the Transformers AST only.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${PYTHON:-python3}
"$python" -B formal/codec/verify.py --cpu
"$python" -B formal/cache/verify.py
"$python" -B formal/sampling/verify.py
"$python" -B formal/fp/verify.py --mutations
"$python" -B formal/vision/verify.py --mutations --rust
