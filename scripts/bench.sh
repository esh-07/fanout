#!/usr/bin/env bash
# Every number and figure in the README. The timed runs go first, alone; the
# sweeps then run as four single-threaded processes. About 25 minutes on 4 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ ! -f checkpoints/char-gpt.pt ]; then
  echo "no checkpoint (run scripts/train.sh for one); using a seeded random init; costs match except the memory sweep's preempting prefix-cache cells"
fi
python3 scripts/bench.py all --jobs 4
python3 scripts/plots.py
python3 scripts/report.py > /dev/null
echo "results/ figures/ and the README tables are up to date"
