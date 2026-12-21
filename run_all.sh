#!/bin/bash
# Lecture numbers, initial student weights and the learned real scores (cache used by the later runs).
# Usage: run_all.sh <python> <out_dir>
set -euo pipefail
PY=$1; OUT=$2; PAR=${3:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
$PY "$HERE/lecture_repro.py" "$OUT/lecture_repro.json" | tee "$OUT/logs/lecture_repro.log"
# initial weights and learned real scores first, one at a time, so parallel runs only read the cache
for s in 0 1 2 3 4; do
  $PY -c "import sys; sys.path.insert(0, '$HERE'); import toy, torch
d = 'cuda' if torch.cuda.is_available() else 'cpu'
toy.get_init($s, '$OUT/cache', d); toy.get_teacher('n20000', $s, '$OUT/cache', d); toy.get_teacher('n200', $s, '$OUT/cache', d)"
  $PY "$HERE/toy.py" --arm init --seed $s --out "$OUT" --cache "$OUT/cache" 2>&1 | grep -v load_state_dict | tee -a "$OUT/logs/init.log"
done
touch "$OUT/DONE"
