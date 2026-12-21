#!/bin/bash
# The setting closest to the paper. ODE initialization, one random exit step per batch shared by all
# chunks, gradient through that step only, critic:generator 5:1. Evaluated along training (600 iterations =
# 120 generator updates is the length of the released recipe).
# Usage: run_all5.sh <python> <out_dir> <cache_of_run2> [parallel]
set -euo pipefail
PY=$1; OUT=$2; C2=$3; PAR=${4:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C2"/*.pt "$OUT/cache/"
{ for s in 0 1 2 3 4; do for t in exact n200; do for a in sf hr; do echo "$a $t $s"; done; done; echo "ctl exact $s"; done; } |
  xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --init ode --exit random --eval_at 600,3000,10000 --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5.log" 2>&1 || echo "FAILED $3 $4 $5" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
