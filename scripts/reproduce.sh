#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
./build.sh
if [[ ! -x refenv/bin/python ]]; then
    python3 -m venv refenv
fi
refenv/bin/python -m pip install -r checks/requirements-native.txt
mkdir -p tests
make build/native_attention_test build/codec_test
./build/native_attention_test | tee tests/attn.log
./build/codec_test model.idx draft.idx | tee tests/codec.log
export DRAFT_WIDTH=${DRAFT_WIDTH:-8}
export LINK_TILE=${LINK_TILE:-1024}
./scripts/verify.sh
./scripts/bench.sh "${1:-run-$(date +%Y%m%d-%H%M%S)}"
