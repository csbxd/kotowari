#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./scripts/prepare_cuda.sh
./scripts/prepare_model.sh
make -j"${JOBS:-3}"
