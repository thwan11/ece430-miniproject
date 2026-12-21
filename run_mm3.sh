#!/bin/bash
# Moving MNIST: the three methods x seeds 0-2 from stored initial weights, then the extended evaluation.
# Usage: run_mm3.sh <python> <work_dir>
# <work_dir> must contain data/ (python mm.py --cmd data), teacher_s0.pt (--cmd teacher), init_s{0,1,2}.pt (--cmd init)
# and feat.pt (the feature network written by the first training). The stored results were produced with these
# commands on three GPUs; mm_run2 is the same set of trainings run once before (results/mm_run2).
set -uo pipefail
PY=$1; W=$2
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W/mm_run3" "$W/mm_eval1"
cp "$W/feat.pt" "$W/mm_run3/feat.pt"
A="--teacher $W/teacher_s0.pt --data $W/data --out $W/mm_run3 --amp --dim 256 --depth 6"
for a in sf hr ctl; do for s in 0 1 2; do
  $PY "$HERE/mm.py" --cmd train --arm $a --iters 2000 --bs 64 --seed $s --init "$W/init_s$s.pt" $A > "$W/mm_run3/${a}_s$s.log" 2>&1 || echo "FAILED $a $s" >> "$W/mm_run3/failed.txt"
done; done
if [ -e "$W/mm_run3/failed.txt" ]; then cat "$W/mm_run3/failed.txt"; exit 1; fi
$PY "$HERE/mm_eval.py" --teacher "$W/teacher_s0.pt" --feat "$W/feat.pt" --data "$W/data" --out "$W/mm_eval1" --dim 256 --depth 6 --amp \
  --models "$W"/init_s*.pt "$W"/mm_run3/sf_s*.pt "$W"/mm_run3/hr_s*.pt "$W"/mm_run3/ctl_s*.pt > "$W/mm_eval1/log.txt" 2>&1
