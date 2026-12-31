#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p validation
# Run exclusively after preparing fixtures and PyTorch outputs.
sha256sum build/kotowari > validation/binary.sha256
{ echo 'SP 1 0 0 -'; head -3 checks/short.in | sed 's/\.out$/.sp.out/'; } > tests/sp.in
./build/kotowari 1048576 8192 0 1 1 <tests/sp.in >tests/sp.ids 2>validation/sp-engine.log
.venv/bin/python -m checks.metrics sp.torch sp.out >validation/sp.jsonl
.venv/bin/python -m checks.metrics torch >validation/base.jsonl
.venv/bin/python -m checks.validate_engine >validation/engine.jsonl 2>validation/worker.log &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
while kill -0 "$pid" 2>/dev/null; do
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits
    sleep .25
done >validation/memory.csv
wait "$pid"
trap - EXIT
