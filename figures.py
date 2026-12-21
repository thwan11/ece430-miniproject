"""Report figures. Usage: python figures.py results figs   (reads results/run2..run6, writes fig_main and fig_analysis)"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def load(run, tag):
    """All seeds of one configuration, e.g. load('run2', 'hr_n200'), ordered by seed."""
    fs = sorted(glob.glob(os.path.join(src, run, tag + "_s[0-9].json")))
    return [json.load(open(f)) for f in fs]


def val(run, tag, key):
    return np.array([d["eval"][key] for d in load(run, tag)])


NAME = {"sf": "Self Forcing", "hr": "Hybrid rollout", "ctl": "Control (loss only)", "tf": "TF + DMD"}
COL = {"sf": "#1f77b4", "hr": "#d62728", "ctl": "#7f7f7f", "tf": "#2ca02c"}
MK = {"sf": "o", "hr": "s", "ctl": "^", "tf": "D"}
TEACH = ["exact", "n20000", "n2000", "n600", "n200"]
TLAB = ["exact", "20k", "2k", "600", "200"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# ---- Figure 1: reproduction and main comparison (last-step-only training, run 2)
fig, ax = plt.subplots(1, 3, figsize=(5.8, 1.95))
fr = np.arange(1, 101)
for a in ["tf", "ctl", "hr", "sf"]:
    v = val("run2", a + "_exact", "var_per_frame")
    m, s = v.mean(0), v.std(0, ddof=1)
    ax[0].plot(fr, m, color=COL[a], lw=1.2, ls="--" if a == "ctl" else "-", label=NAME[a])
    ax[0].fill_between(fr, m - s, m + s, color=COL[a], alpha=0.2, lw=0)
ax[0].axhline(1.0, color="k", lw=0.6, ls=":")
ax[0].axvspan(1, 21, color="k", alpha=0.05, lw=0)
ax[0].set_xlabel("frame"); ax[0].set_ylabel("variance"); ax[0].set_title("(a) closed-form real score", fontsize=8)
ax[0].legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.42))
for j, (key, title) in enumerate([("kl_85_100", "(b) KL, frames 85-100"), ("kl_1_16", "(c) KL, frames 1-16")]):
    x = np.arange(len(TEACH))
    for i, a in enumerate(["sf", "hr", "ctl"]):
        m = [val("run2", a + "_" + t, key).mean() for t in TEACH]
        s = [val("run2", a + "_" + t, key).std(ddof=1) for t in TEACH]
        ax[j + 1].errorbar(x + (i - 1) * 0.12, m, yerr=s, color=COL[a], marker=MK[a], ms=3.5, lw=1,
                           ls="--" if a == "ctl" else "-", capsize=2, label=NAME[a])
    ax[j + 1].set_yscale("log"); ax[j + 1].set_xticks(x); ax[j + 1].set_xticklabels(TLAB, fontsize=6.5)
    ax[j + 1].set_xlabel("real score: exact or trained on N"); ax[j + 1].set_title(title, fontsize=8)
ax[1].set_ylabel("KL to truth")
fig.tight_layout(pad=0.4)
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(out, "fig_main." + ext), dpi=200, bbox_inches="tight", pad_inches=0.03)

# ---- Figure 2: where the effect comes from, and the paper-setting failure
fig, ax = plt.subplots(1, 3, figsize=(5.8, 1.95))
# (a) paired KL difference to Self Forcing against the weight of the prefix denoising loss
W = {"n200": [(0, "run3", "hrc_n200"), (0.04, "run3", "hr-lam0.04_n200"), (0.2, "run3", "hr-lam0.2_n200"),
              (1, "run2", "hr_n200"), (2, "run6", "hr-lam2.0_n200"), (5, "run6", "hr-lam5.0_n200")],
     "n600": [(0, "run3", "hrc_n600"), (1, "run2", "hr_n600"), (2, "run6", "hr-lam2.0_n600"), (5, "run6", "hr-lam5.0_n600")]}
for t, c, lab in [("n200", "#d62728", "200 sequences"), ("n600", "#9467bd", "600 sequences")]:
    sf = {d["seed"]: d["eval"]["kl_85_100"] for d in load("run2", "sf_" + t)}
    xs, m, s = [], [], []
    for w, run, tag in W[t]:
        diff = [d["eval"]["kl_85_100"] - sf[d["seed"]] for d in load(run, tag)]
        xs.append(w); m.append(np.mean(diff)); s.append(np.std(diff, ddof=1))
    pos = [{0: 0, 0.04: 1, 0.2: 2, 1: 3, 2: 4, 5: 5}[w] for w in xs]
    if t == "n600":   # weights 0.04 and 0.2 were not run at N=600: do not join weight 0 to weight 1
        ax[0].errorbar(pos[:1], m[:1], yerr=s[:1], color=c, marker="s", ms=3.5, lw=1, capsize=2)
        pos, m, s = pos[1:], m[1:], s[1:]
    ax[0].errorbar(pos, m, yerr=s, color=c, marker="s", ms=3.5, lw=1, capsize=2, label=lab)
ax[0].axhline(0, color="k", lw=0.6, ls=":")
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(["0", "0.04", "0.2", "1", "2", "5"])
ax[0].set_xlabel("prefix-loss weight (x calibrated)"); ax[0].set_ylabel("KL(85-100) minus Self Forcing")
ax[0].set_title("(a) inaccurate real score", fontsize=8); ax[0].set_ylim(-2.1, 3.4); ax[0].legend(frameon=False, fontsize=6, loc="upper left")
# (b) accurate real score: variance of frame 1 and late KL against the weight
E = [(0, "run3", "hrc_exact"), (0.04, "run3", "hr-lam0.04_exact"), (0.2, "run3", "hr-lam0.2_exact"), (1, "run2", "hr_exact")]
v1 = [np.array([d["eval"]["var_per_frame"][0] for d in load(r, tg)]) for _, r, tg in E]
kl = [val(r, tg, "kl_1_16") for _, r, tg in E]
ax[1].errorbar(range(4), [v.mean() for v in v1], yerr=[v.std(ddof=1) for v in v1], color="#d62728", marker="s", ms=3.5, lw=1, capsize=2)
ax[1].axhline(1, color="k", lw=0.6, ls=":"); ax[1].set_ylim(0, 1.1)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["0", "0.04", "0.2", "1"])
ax[1].set_xlabel("prefix-loss weight (x calibrated)"); ax[1].set_ylabel("variance of frame 1", color="#d62728")
ax2 = ax[1].twinx(); ax2.spines["right"].set_visible(True)
ax2.errorbar(range(4), [k.mean() for k in kl], yerr=[k.std(ddof=1) for k in kl], color="#555555", marker="o", ms=3.5, lw=1, ls="--", capsize=2)
ax2.set_yscale("log"); ax2.set_ylabel("KL, frames 1-16 (dashed)", color="#555555")
ax[1].set_title("(b) closed-form real score", fontsize=8)
# (c) paper setting: variance of frame 1 when sampling stops at each denoising step
runs = load("run5", "sf-ode-rexit_exact")
its = [c["it"] for c in runs[0]["eval_curve"]] + [runs[0]["args"]["iters"]]
for e, c in zip(range(4), ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]):
    ys = np.array([[c_["by_exit"][str(e)]["var_1"] for c_ in d["eval_curve"]] + [d["eval_by_exit"][str(e)]["var_1"]] for d in runs])
    ax[2].errorbar(range(len(its)), ys.mean(0), yerr=ys.std(0, ddof=1), color=c, marker="o", ms=3, lw=1, capsize=2, label=f"after step {e + 1}")
ax[2].axhline(1, color="k", lw=0.6, ls=":"); ax[2].set_ylim(0.45, 1.25)
ax[2].set_xticks(range(len(its))); ax[2].set_xticklabels([f"{i // 1000}k" if i >= 1000 else str(i) for i in its], fontsize=6.5)
ax[2].set_xlabel("fake-score updates"); ax[2].set_ylabel("variance of frame 1")
ax[2].set_title("(c) random exit step (paper setting)", fontsize=8); ax[2].legend(frameon=False, fontsize=5.5, loc="lower right", bbox_to_anchor=(1.02, -0.02), borderaxespad=0.2)
fig.tight_layout(pad=0.4)
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(out, "fig_analysis." + ext), dpi=200, bbox_inches="tight", pad_inches=0.03)
# ---------------- Moving MNIST: references and example rollouts (first stored sample of each, seed 0) ----------------
# each PNG is a grid of 8 clips, cells of 66 px with a 2 px border. Real video and samples of the real score are
# 16-frame clips (every frame); the rollouts are 64 frames, stored every second frame.
def cell(path, col):
    return plt.imread(path)[2:66, 2 + 66 * col: 66 + 66 * col]
FRAMES = [1, 7, 15, 33, 63]
ROWS = [("Real", "mm_tcheck/real.png", 1), ("Real score", "mm_tcheck/teacher_200steps.png", 1),
        ("Self Forcing", "mm_run3/sf_s0_rollout.png", 2), ("Hybrid", "mm_run3/hr_s0_rollout.png", 2),
        ("Control", "mm_run3/ctl_s0_rollout.png", 2)]
fig, ax = plt.subplots(len(ROWS), len(FRAMES), figsize=(1.9, 2.0))
for i, (nm, f, step) in enumerate(ROWS):
    for j, fr in enumerate(FRAMES):
        a_ = ax[i, j]; a_.set_xticks([]); a_.set_yticks([])
        for sp in a_.spines.values():
            sp.set_visible(False)
        if (fr - 1) // step < (16 if step == 1 else 32):
            a_.imshow(cell(os.path.join(src, f), (fr - 1) // step), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            a_.imshow(np.ones((64, 64)), cmap="gray", vmin=0, vmax=1, alpha=0); a_.patch.set_alpha(0)   # beyond the 16-frame clip
        if i == 0:
            a_.set_title(str(fr), fontsize=6, pad=2)
    ax[i, 0].set_ylabel(nm, fontsize=6, rotation=0, ha="right", va="center", labelpad=3)
ax[0, 3].text(1.02, -0.02, "16-frame\nclips", transform=ax[0, 3].transAxes, ha="center", va="center", fontsize=5.5, color="0.35")
fig.suptitle("(d) Moving MNIST, frame", fontsize=8, y=0.99)
fig.subplots_adjust(wspace=0.04, hspace=0.04)
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(out, "fig_mm." + ext), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote", out)
