#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

fa=${FA_DIR:-fa}
revision=928cdea0aaa96ea99a366109cc64d4207a69b84d
cutlass=7127592069c2fe01b041e174ba4345ef9b279671

if [[ ! -e "$fa" ]]; then
    git clone --no-checkout --depth 1 https://github.com/Dao-AILab/flash-attention.git "$fa"
    git -C "$fa" fetch --depth 1 origin "$revision"
    git -C "$fa" checkout --detach "$revision"
    git -C "$fa" submodule update --init --depth 1 csrc/cutlass
fi

if [[ $(git -C "$fa" rev-parse HEAD) != "$revision" ||
      $(git -C "$fa/csrc/cutlass" rev-parse HEAD) != "$cutlass" ]]; then
    echo "Unexpected FlashAttention or CUTLASS revision in $fa" >&2
    exit 1
fi
