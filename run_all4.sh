#!/bin/bash
# Gradient through all four denoising steps, and ODE initialization with the last step only.
# Usage: run_all4.sh <python> <out_dir> <cache_of_run2> [parallel]
set -euo pipefail
PY=$1; OUT=$2; C2=$3; PAR=${4:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C2"/*.pt "$OUT/cache/"
{ for s in 0 1 2 3 4; do for t in exact n200; do for a in sf hr; do echo "$a $t $s tf last all"; done; done
    echo "ctl exact $s tf last all"
    echo "sf exact $s ode last last"; done; } |
  xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --init $6 --exit $7 --grad $8 --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5_$6_$7_$8.log" 2>&1 || echo "FAILED $3 $4 $5 $6 $7 $8" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
