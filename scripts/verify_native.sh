#!/usr/bin/env bash
# Compare one real input at native BF16 boundaries, retaining evidence.
# Examples: ./scripts/verify_native.sh tests/code.bin validation/code
#           SP=1 ./scripts/verify_native.sh tests/code.bin validation/sp
#           ./scripts/verify_native.sh tests/visual.bin validation/vision tests/code.png
#           VIDEO_DIR=validation/clips/bias72 ./scripts/verify_native.sh validation/clips/bias72/prompt.bin validation/video
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if (( $# < 2 || $# > 3 )); then
    echo 'usage: verify_native.sh TOKENS.bin FRESH_EVIDENCE_DIR [IMAGE]' >&2
    exit 2
fi
py=${PYTHON:-refenv/bin/python}
ids=$1
out=$2
image=${3:-}
worker=build/kotowari-trace
host=target/release/kotowari
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ ! -f "$ids" || "$ids" =~ [[:space:]] ]]; then
    echo 'Expected a readable token file with a whitespace-free path.' >&2
    exit 2
fi
n=$(stat -c '%s' "$ids")
if (( n < 4 || n % 4 != 0 || n > 4096 * 4 )); then
    echo 'A single trace takes 1 to 4096 int32 tokens.' >&2
    exit 2
fi
if [[ -e "$out" ]]; then
    echo 'Evidence directory already exists.' >&2
    exit 2
fi
mkdir -p "$out"
make "$worker"
if [[ ${KOTOWARI_NATIVE_OFFICIAL:-0} == 1 ]]; then
    "$py" -m checks.checkpoint_pair --reference-only --official "${KOTOWARI_MODEL_DIR:?}" > "$out/model.json"
else
    "$host" verify > "$out/model.json"
fi
"$host" prepare
sha256sum "$worker" "$host" > "$out/programs.sha256"

# Force both processes to resolve exactly the reference GPU libraries. Test
# against the wheel by digest, not against the machine's CUDA toolkit.
blas=$("$py" -c 'from importlib.metadata import distribution
d = distribution("nvidia-cublas")
if d.version != "13.4.3.11": raise SystemExit("wrong cuBLAS wheel")
print(d.locate_file("nvidia/cu13/lib"))')
libs=$(mktemp -d "$PWD/build/verify.XXXXXXXX")
trap 'rm -rf -- "$libs"' EXIT
for soname in libcublas.so.13 libcublasLt.so.13; do
    cmp "build/blas/$soname" "$blas/$soname"
    ln -s "$blas/$soname" "$libs/$soname"
done
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset KOTOWARI_TRACE_DIR KOTOWARI_TRACE_IMAGE KOTOWARI_TRACE_VIDEO KOTOWARI_TRACE_TAIL KOTOWARI_TRACE_ATTN KOTOWARI_VISION_TRACE
native=()
if [[ -n ${VIDEO_DIR:-} ]]; then
    cmp "$VIDEO_DIR/normalized.bf16" "$VIDEO_DIR/worker.bf16"
    cp "$VIDEO_DIR/manifest.json" "$out/video.json"
    export KOTOWARI_TRACE_VIDEO="$VIDEO_DIR/worker.bf16"
    native+=(--video "$VIDEO_DIR/normalized.bf16")
fi
if [[ -n "$image" ]]; then
    "$py" -m checks.native_vision --out "$out/images" --device cuda:0 "$image"
    base=${image##*/}
    ref="$out/images/${base%.*}"
    "$py" -m checks.native_vision --reference "$ref" --actual "$out/pixels" \
        --worker "$worker" --preprocessor "$host" --report "$out/vision.json" "$image"
    export KOTOWARI_TRACE_IMAGE="$out/pixels/normalized.bf16"
    native+=(--image "$ref/normalized.bf16")
fi
if (( n > 128 * 4 )); then
    export KOTOWARI_TRACE_TAIL=${TAIL:-4}
    native+=(--tail "$KOTOWARI_TRACE_TAIL")
fi
if [[ ${SP:-0} == 1 ]]; then
    "$py" -m checks.directions > "$out/directions.json"
    native+=(--sp)
    echo 'SP 1 0 0 -' > "$out/job"
else
    : > "$out/job"
fi
printf '%s 0 0 0 -\n' "$ids" >> "$out/job"
case_name=${ids##*/}
ref="$out/native/${case_name%.*}"
"$py" -m checks.native_text --device cuda:0 --out "$out/native" "${native[@]}" "$ids"
KOTOWARI_TRACE_DIR="$out/ranks" LINK_TILE=1024 "$worker" 4096 4096 0 1 0 < "$out/job" \
    > "$out/worker.stdout" 2> "$out/worker.log"
raw="$out/ranks/0"
merged="$out/merged"
"$py" -m checks.compare_traces merge "$raw" "$merged" > "$out/merge.json"
# Status 1 reports actual differences. It is expected only at the two
# diagnostic stages. Invalid traces and all later errors fail the run.
"$py" -m checks.compare_traces compare "$ref" "$raw" > "$out/direct.json" || test "$?" = 1
"$py" -m checks.native_replay --device cuda:0 "$merged" > "$out/replay.json" || test "$?" = 1
"$py" -m checks.native_text_tree --device cuda:0 --replay "$out/replay.json" "$merged" > "$out/tree.json"
"$py" -m checks.reduce_attention "$merged" --device cuda:0 --replay "$out/replay.json" > "$out/attention.json"
"$py" -m checks.reduce_linear --device cuda:0 --dynamic --calibrate-controls "$raw" "$merged" "$out/replay.json" > "$out/linear.json"
"$py" -m checks.native_text_coverage "$ref" "$merged" --require-paired --require-calibrated --cuda "$raw" --blas-dir "$blas" \
    --replay "$out/replay.json" \
    --tree "$out/tree.json" --attention "$out/attention.json" --linear "$out/linear.json" \
    | tee "$out/coverage.json"
# Report rankings and losses for interpretation only after all strict checks.
"$py" -m checks.metrics --native "$ref" --merged "$merged" > "$out/metrics.json"
