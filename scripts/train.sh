#!/usr/bin/env bash
# Train the byte-level model on this interpreter's stdlib source (12 minutes, one thread).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
python3 scripts/train.py --minutes 12 "$@"
