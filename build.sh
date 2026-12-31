#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./scripts/prepare_cuda.sh
./scripts/prepare_blas.sh
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
./scripts/prepare_model.sh
make -j"${JOBS:-3}"
