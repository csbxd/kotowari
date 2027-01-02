#!/usr/bin/env bash
# Offline, dedicated GPUs. Requires the output from build_delta.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ $# != 2 || ${KOTOWARI_RUN_GPU_TESTS:-0} != 1 ]]; then
    echo 'usage: KOTOWARI_RUN_GPU_TESTS=1 scripts/validate_delta.sh DELTA_DIR NEW_REPORT_DIR' >&2
    exit 2
fi
cpu=$(realpath "$1")
out=$(realpath -m "$2")
test ! -e "$out"
mkdir -p "$out"
py=${PYTHON:-refenv/bin/python}
export KOTOWARI_DELTA_FILE="$cpu/weights.delta"
export KOTOWARI_MODEL_DIR="${KOTOWARI_MODEL_DIR:-$HOME/models/coder393/BF16}"
export KOTOWARI_WORKER="$PWD/build/kotowari" KOTOWARI_CHUNK=4096
read -r KOTOWARI_DELTA_SHA256 _ < "$cpu/weights.delta.sha256"
export KOTOWARI_DELTA_SHA256
"$py" -m checks.delta_result --cpu "$cpu" > "$out/cpu.json"
for f in model.idx vision.idx draft.idx direction.bin; do cmp "$cpu/coder/$f" "$f"; done
sha256sum build/kotowari target/release/kotowari > "$out/versions.sha256"
mkdir -p tests
"$py" -m checks.prompts > "$out/prompts.log"
if [[ ${KOTOWARI_FULL_SCORES:-0} == 1 ]]; then
    "$py" -m checks.needles > "$out/needles.log"
fi
"$KOTOWARI_WORKER" 1048576 4096 0 1 1 delta-bench "$cpu/official" "${PAIRS:-20}" \
    > "$out/switch.jsonl" 2> "$out/switch.log" &
pid=$!
echo "$pid" > "$out/worker.pid"
nvidia-smi --query-compute-apps=timestamp,pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits \
    -lms 200 > "$out/memory.tmp" &
sampler=$!
trap 'kill "$sampler" "$pid" 2>/dev/null || true' EXIT
wait "$pid"
kill "$sampler" 2>/dev/null || true
wait "$sampler" 2>/dev/null || true
trap - EXIT
awk -F', ' -v id="$pid" '$2 == id { print }' "$out/memory.tmp" > "$out/memory.csv"
test -s "$out/memory.csv"
rm "$out/memory.tmp"
"$py" -m checks.delta_result --cpu "$cpu" --gpu "$out/switch.jsonl" | tee "$out/result.json"
"$py" -m checks.delta_inference --official "$cpu/official" --out "$out/inference" \
    > "$out/inference.json" 2> "$out/inference.log"
cargo test --release --locked --lib -- --ignored --exact slot::step_scores::committed_delta \
    --nocapture --test-threads=1 > "$out/slot.log" 2>&1
grep '^{"test":"delta_scores"' "$out/slot.log" > "$out/slot.json"
echo "All differential checks passed."
