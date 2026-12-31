#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tests
.venv/bin/python -m checks.prompts
.venv/bin/python -m checks.needles
sed 's/[.]out/.raw/g' checks/short.in > tests/raw.in
./build/kotowari 4096 2048 1 1 0 < tests/raw.in > tests/raw.ids 2> tests/raw.log
./build/kotowari 1048576 8192 0 1 1 < checks/short.in > tests/packed.ids 2> tests/packed.log
cmp tests/raw.ids tests/packed.ids
.venv/bin/python -m checks.metrics raw | tee tests/raw.jsonl
for name in code zh reason; do cmp "tests/$name.raw" "tests/$name.out"; done
refenv/bin/python -m checks.reference >tests/reference.log 2>&1
.venv/bin/python -m checks.metrics torch | tee tests/reference.jsonl
