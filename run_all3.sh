#!/bin/bash
# Context only (hrc), and the hybrid with the denoising weight scaled down.
# Usage: run_all3.sh <python> <out_dir> <cache_of_run2> [parallel]
set -euo pipefail
PY=$1; OUT=$2; C2=$3; PAR=${4:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C2"/*.pt "$OUT/cache/"            # same initial weights and real-score networks
{ for s in 0 1 2 3 4; do for t in exact n20000 n2000 n600 n200; do for a in hrc; do echo "$a $t $s 1.0"; done; done; done
  for s in 0 1 2 3 4; do for t in exact n200; do for l in 0.2 0.04; do echo "hr $t $s $l"; done; done; done; } |
  xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --lam_scale $6 --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5_l$6.log" 2>&1 || echo "FAILED $3 $4 $5 $6" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
