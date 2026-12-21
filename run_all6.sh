#!/bin/bash
# Sixth run (diagnostics): (a) paper-style setting with the denoising weight scaled down, to see whether the
# collapse of hybrid there is a matter of the weight; (b) last-step setting with the weight scaled up at
# inaccurate real scores, to trace the trade-off.
# Usage: run_all6.sh <python> <out_dir> <cache_of_run2> [parallel]
set -euo pipefail
PY=$1; OUT=$2; C2=$3; PAR=${4:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C2"/*.pt "$OUT/cache/"
{ for s in 0 1 2 3 4; do
    for l in 0.2 0.04; do echo "hr exact $s $l ode random"; done
    for t in n200 n600; do for l in 2.0 5.0; do echo "hr $t $s $l tf last"; done; done
  done; } |
  xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --lam_scale $6 --init $7 --exit $8 --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5_l$6_$7_$8.log" 2>&1 || echo "FAILED $3 $4 $5 $6 $7 $8" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
