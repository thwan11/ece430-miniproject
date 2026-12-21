# Self Forcing and hybrid rollout on a toy video

Mini-project for 430.758 Topics in Signal Processing (Generative Diffusion Model), Track F.
The four-page report is submitted separately. Everything runs from single files with PyTorch only (figures need matplotlib).

## One command per figure and table

All numbers of the report are computed from the JSON files in `results/` (one file per training, with its
arguments and seed). They can be regenerated without a GPU:

| Item | Command |
|---|---|
| Lecture numbers (Section 3) | `python lecture_repro.py` |
| Figure 1 and Figure 2 | `python figures.py results figs` |
| Tables 1 and 2 and the numbers in the text (toy statistics, paired differences, mean errors, Moving MNIST ranges, process-hours) | `python tables.py results` |

## Re-running the trainings

One training is one call, about 4 to 8 minutes on a GPU:

```
python toy.py --arm sf --teacher exact --seed 0 --out out          # Self Forcing, last-step-only
python toy.py --arm hr --teacher n200 --seed 0 --out out           # hybrid rollout, real score from 200 sequences
python toy.py --arm sf --teacher exact --seed 0 --init ode --exit random --out out   # paper setting
python toy.py --arm sf --teacher exact --seed 0 --grad all --out out                 # all-step gradient
```

Arms: `sf` Self Forcing, `tf` TF+DMD, `hr` hybrid, `ctl` control, `hrc` context only, `hrp` prefix DMD,
`ctlp` Self Forcing plus the denoising loss. `--lam_scale` multiplies the calibrated weight of the prefix loss.
Seeds are 0 to 4 for the toy and 0 to 2 for Moving MNIST; the learned real scores are trained once per seed and cached.

The full sets are the run scripts (`<python> <out_dir> [<cache folder of run 2>] [parallel]`; `run_all2.sh` takes the cache folder of `run_all.sh`).
`results/run1` holds only the lecture numbers and the evaluation of the initial weights:

| Script | Content | Used in |
|---|---|---|
| `run_all.sh` | lecture numbers, initial student weights, learned real scores (the cache of the later runs) | Section 3 |
| `run_all2.sh` | Self Forcing, hybrid, control, TF+DMD at five real-score accuracies | Table 1, Table 2, Figure 1, Figure 2(a, b), Section 4 |
| `run_all3.sh` | context only; hybrid with the weight scaled down | Table 2, Figure 2(a, b), Section 4 |
| `run_all4.sh` | all-step gradient; ODE initialization with the last step | Section 3, Section 4 |
| `run_all5.sh` | paper setting (ODE initialization, one random exit step per batch) | Table 1, Figure 2(c), Sections 3 and 4 |
| `run_all6.sh` | weight scaled up (last-step) and down (paper setting) | Figure 2(a), Section 4 |
| `run_all7.sh` | prefix DMD and Self Forcing + denoising loss with the hybrid's weight (`run7_jobs.txt`) | Table 2, Section 4 |
| `run_all8.sh` | hybrid and control with prefixes drawn only from the N sequences the learned real score was trained on (`--prefix_data teacher`, `run8_jobs.txt`) | Section 4 |

The stored results were produced by earlier revisions of `toy.py` with the same numerics; re-running `hrp exact 0` of `run7_jobs.txt` with this revision
reproduces the stored KL to the last digit. Output paths inside the JSON files were replaced by `out/`.

Every method that has a prefix loss uses the hybrid's calibrated weight; `run7_jobs.txt` and `run8_jobs.txt` pass it explicitly with `--lam`
(rounded to six decimals), which is what the stored results used.

Run 8 regenerates the real score's training sequences with the same generator call as `train_teacher` (seed 1000 + s on the same device);
the sequences themselves were not stored, so their equality rests on determinism.

GPU-hours in the report are estimates: the JSON files record process time (`python tables.py results`, last block),
and several trainings shared one GPU. The evaluation and teacher-check jobs of Moving MNIST did not record time.

## Other files

- Moving MNIST commands (`D` data folder, `W` work folder; for `run_mm3.sh` use `D` = `W/data`; `run_mm3.sh <python> <work_dir>` runs the trainings and the evaluation):
  `python mm.py --cmd data --data D --out W`,
  `python mm.py --cmd teacher --data D --out W --amp --dim 256 --depth 6 --steps 30000`,
  `python mm.py --cmd init --seed S --teacher W/teacher_s0.pt --data D --out W --amp --dim 256 --depth 6 --steps 5000 --bs 64`,
  `python mm.py --cmd train --arm sf|hr|ctl --seed S --teacher W/teacher_s0.pt --init W/init_sS.pt --data D --out W --iters 2000 --bs 64 --amp --dim 256 --depth 6`,
  `python mm_teacher_check.py --teacher W/teacher_s0.pt --feat W/feat.pt --data D --out W/tcheck --amp --dim 256 --depth 6` (`results/mm_tcheck`).
  The Moving MNIST numbers of the report are aggregated from the stored JSON files by `tables.py`; `figs/fig_mm.png` (not used in the report) has no command.
  Implementation note: the fake score starts from the real-score weights, and its flag embedding is newly initialized, identically for every method.
- `mm.py`, `mm_eval.py`, `run_mm3.sh`: Moving MNIST check (Section 4). `results/mm_run2` and `results/mm_run3` are the two repetitions (3 seeds each), `results/mm_eval1` the extended evaluation with its validation (`reference.json`), `figs/fig_mm.png` example rollouts (top to bottom: teacher-forcing initialization, Self Forcing, hybrid, control). Arguments are stored in each result file.
