#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tests
./run.sh '用一句话解释二分查找。' --max-new 256 >tests/chat.answer 2>tests/chat.log
grep '二分查找' tests/chat.answer
