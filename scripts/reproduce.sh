#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
./build.sh
if [[ ! -x refenv/bin/python ]]; then
    python3 -m venv refenv
fi
refenv/bin/python -m pip install -r checks/requirements.txt
mkdir -p tests
make build/attention_test
./build/attention_test | tee tests/attn.log
export DRAFT_WIDTH=${DRAFT_WIDTH:-14}
export LINK_TILE=${LINK_TILE:-1024}
./scripts/verify.sh
./scripts/bench.sh "${1:-run-$(date +%Y%m%d-%H%M%S)}"
