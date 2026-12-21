#!/bin/bash
# Self Forcing, hybrid and control at five real-score accuracies, TF+DMD at three (adds the real scores n2000 and n600).
# Usage: run_all2.sh <python> <out_dir> <cache_of_run1> [parallel]
set -euo pipefail
PY=$1; OUT=$2; C1=$3; PAR=${4:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cache" "$OUT/logs"
cp "$C1"/*.pt "$OUT/cache/"            # same initial weights and real-score networks as run 1
for s in 0 1 2 3 4; do
  $PY -c "import sys; sys.path.insert(0, '$HERE'); import toy, torch
d = 'cuda' if torch.cuda.is_available() else 'cpu'
toy.get_teacher('n2000', $s, '$OUT/cache', d); toy.get_teacher('n600', $s, '$OUT/cache', d)"
done
{ for s in 0 1 2 3 4; do for t in exact n20000 n2000 n600 n200; do for a in sf hr ctl; do echo "$a $t $s"; done; done; done
  for s in 0 1 2 3 4; do for t in exact n20000 n200; do echo "tf $t $s"; done; done; } |
  xargs -P "$PAR" -L 1 bash -c '$0 "$1/toy.py" --arm $3 --teacher $4 --seed $5 --iters 20000 --out "$2" --cache "$2/cache" > "$2/logs/$3_$4_s$5.log" 2>&1 || echo "FAILED $3 $4 $5" >> "$2/logs/failed.txt"' "$PY" "$HERE" "$OUT"
if [ -e "$OUT/logs/failed.txt" ]; then cat "$OUT/logs/failed.txt"; exit 1; fi
touch "$OUT/DONE"
