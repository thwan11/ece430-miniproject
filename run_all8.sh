#!/bin/bash
# Eighth run: hybrid and control with prefixes drawn only from the N sequences the learned real score was
# trained on (--prefix_data teacher), weight pinned to the hybrid's of run 2 (same seed and teacher).
# Question: does the gain at N=200 survive when the prefix loss sees no more real data than the real score did?
# Usage: run_all8.sh <python> <out_dir> <cache_of_run2> [parallel]   (reads run8_jobs.txt: arm teacher seed lambda)
set -euo pipefail
PY=$1; OUT=$2; C2=$3; PAR=${4:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C2"/*.pt "$OUT/cache/"
xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --lam $6 --prefix_data teacher --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5.log" 2>&1 || echo "FAILED $3 $4 $5" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT" < "$HERE/run8_jobs.txt"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
