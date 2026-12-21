#!/bin/bash
# Prefix DMD (hrp) and Self Forcing + denoising loss (ctlp) with the SAME
# weight as the hybrid of the same seed and teacher (passed with --lam), so that only the DMD coverage differs.
# Usage: run_all7.sh <python> <out_dir> <cache_of_run2> [parallel]   (reads run7_jobs.txt: arm teacher seed lambda)
set -euo pipefail
PY=$1; OUT=$2; C2=$3; PAR=${4:-6}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C2"/*.pt "$OUT/cache/"
xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --lam $6 --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5.log" 2>&1 || echo "FAILED $3 $4 $5" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT" < "$HERE/run7_jobs.txt"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
