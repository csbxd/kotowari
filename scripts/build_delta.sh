#!/usr/bin/env bash
# Offline only. Nothing under the live service directory is replaced.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ $# != 2 ]]; then
    echo 'usage: scripts/build_delta.sh OFFICIAL_BF16_DIR NEW_OUTPUT_DIR' >&2
    exit 2
fi
official=$(realpath "$1")
coder=$(realpath "${KOTOWARI_MODEL_DIR:-$HOME/models/coder393/BF16}")
py=${PYTHON:-refenv/bin/python}
out=$(realpath -m "$2")
[[ ! -e $out && $coder != "$official" && -f $official/DFlash-2/model.safetensors ]]
mkdir -p "$out"
make build/weight-delta
build/weight-delta self-test
"$py" -m checks.checkpoint_pair --official "$official" --coder "$coder" --count-changed > "$out/pair.json"
for version in coder official; do
    target/release/kotowari prepare --model "${!version}" \
        --direction "${KOTOWARI_DIRECTION_FILE:-$coder/../Muse-Glimmer-1.5-30B-refusal-direction.gguf}" \
        --output "$out/$version"
done
cmp "$out/coder/direction.bin" "$out/official/direction.bin"
for mode in build verify; do
    build/weight-delta "$mode" "$out/coder/model.idx" "$out/official/model.idx" \
        "$out/weights.delta" > "$out/$mode.json"
done
"$py" -m checks.delta_result --cpu "$out"
(cd "$out" && sha256sum weights.delta > weights.delta.sha256 && cat weights.delta.sha256)
