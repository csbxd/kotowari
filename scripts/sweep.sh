#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
head -c 65536 tests/100000.bin >tests/16384.bin
{
  for tile in 0 1024 2048 4096 4096 2048 1024 0; do
    echo TUNE "$tile" 0 0 -
    echo tests/16384.bin 0 0 0 -
  done
} >tests/sweep.in
./build/kotowari 1048576 8192 0 1 1 < tests/sweep.in > tests/sweep.ids 2> tests/sweep.log
grep -E 'communication tile=|16384/16384' tests/sweep.log
