#!/usr/bin/env bash
# Run on an otherwise idle pair of cards after ./build.sh. This exercises
# the production Rust slot, not a reimplementation of its cache planner.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p validation tests
target/release/kotowari verify > validation/checkpoint.json
target/release/kotowari prepare
sha256sum build/kotowari target/release/kotowari > validation/binary.sha256
make -j2 build/codec_test build/native_attention_test
./build/codec_test model.idx draft.idx > validation/codec.log
./build/native_attention_test --bench > validation/attention.log
run_case() {
    KOTOWARI_RUN_GPU_TESTS=1 cargo test --locked --release --lib -- \
        --ignored --exact "$1" --nocapture --test-threads=1 \
        > "validation/$2.log" 2>&1 || { tail -n 10 "validation/$2.log" >&2; exit 1; }
    grep '^{"test":"' "validation/$2.log" > "validation/$2.json"
    grep -q '"passed":true' "validation/$2.json"
}
run_case slot::gpu::acceptance slot
run_case slot::gpu::decode_reuse decode_reuse
run_case slot::step_scores::committed step_scores
echo 'GPU worker, aliases, prefix, cancellation and sampling checks passed.'
