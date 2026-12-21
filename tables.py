"""Every number of the report tables and text. Usage: python tables.py results"""
import glob, json, statistics as st, sys
root = sys.argv[1] if len(sys.argv) > 1 else "results"


def L(run, tag):
    D = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/{run}/{tag}_s[0-9].json"))]
    assert [d["seed"] for d in D] in ([], [0, 1, 2, 3, 4]), f"incomplete seeds for {run}/{tag}"
    return D


def ms(v):
    m, s = st.mean(v), st.stdev(v)
    p = 4 if m < 0.1 else 3 if m < 1 else 2
    return f"{m:.{p}f} +- {s:.{p}f}"


def col(D, key):
    return ms([d["eval"][key] for d in D])


print("Table 1 (closed-form real score): variance 85-100 | lag-1 corr | one-step var | KL 85-100")
for name, run, tag in [("Self Forcing, last-step-only", "run2", "sf_exact"), ("Self Forcing, all-step", "run4", "sf-gall_exact"),
                       ("Self Forcing, paper setting", "run5", "sf-ode-rexit_exact"), ("Self Forcing, ODE init + last step", "run4", "sf-ode_exact"),
                       ("TF+DMD", "run2", "tf_exact")]:
    D = L(run, tag)
    print(f"  {name}: " + " | ".join(f"{st.mean(v):.4f} +- {st.stdev(v):.4f}" for v in ([d["eval"][k] for d in D] for k in ["var_85_100", "lag1_corr", "one_step_var", "kl_85_100"])))

print("\nTable 2 (last-step-only): KL 85-100 [seeds better than Self Forcing]")
# hrp / ctlp: run 7, with the weight of the hybrid of the same seed (exact, n600 and n200 only).
ARMS = [("run2", "sf"), ("run2", "hr"), ("run2", "ctl"), ("run3", "hrc"), ("run7", "hrp"), ("run7", "ctlp")]
for t in ["exact", "n20000", "n2000", "n600", "n200"]:
    sf = {d["seed"]: d["eval"]["kl_85_100"] for d in L("run2", "sf_" + t)}
    out = []
    for run, a in ARMS:
        D = L(run, a + "_" + t)
        if not D:
            out.append(f"{a} -"); continue
        out.append(f"{a} {col(D, 'kl_85_100')} [{sum(d['eval']['kl_85_100'] < sf[d['seed']] for d in D)}]")
    print(f"  {t}: " + " | ".join(out))
    for a in ["hr", "ctl"]:
        diff = [d["eval"]["kl_85_100"] - sf[d["seed"]] for d in L("run2", a + "_" + t)]
        print(f"     paired {a} - sf: mean {st.mean(diff):+.3f}")

print("\nEarly frames (last-step-only): KL 1-16 | variance of frame 1")
for run, tag in [("run2", "sf_exact"), ("run2", "hr_exact"), ("run2", "ctl_exact"), ("run3", "hrc_exact"), ("run7", "hrp_exact"),
                 ("run3", "hr-lam0.04_exact"), ("run3", "hr-lam0.2_exact")]:
    D = L(run, tag)
    print(f"  {tag}: {col(D, 'kl_1_16')} | {st.mean([d['eval']['var_per_frame'][0] for d in D]):.2f}")

print("\nWeight of the prefix loss: KL 85-100 [seeds better than Self Forcing]")
for t, tags in [("n200", [("run3", "hrc"), ("run3", "hr-lam0.04"), ("run3", "hr-lam0.2"), ("run2", "hr"), ("run6", "hr-lam2.0"), ("run6", "hr-lam5.0")]),
                ("n600", [("run3", "hrc"), ("run2", "hr"), ("run6", "hr-lam2.0"), ("run6", "hr-lam5.0")])]:
    sf = {d["seed"]: d["eval"]["kl_85_100"] for d in L("run2", "sf_" + t)}
    for run, a in tags:
        D = L(run, a + "_" + t)
        print(f"  {t} {a}: {col(D, 'kl_85_100')} [{sum(d['eval']['kl_85_100'] < sf[d['seed']] for d in D)}/{len(D)}]")

print("\nTraining schedules: KL 85-100 | KL 1-21 where stored")
for mode, run, suf in [("all-step", "run4", "-gall"), ("paper", "run5", "-ode-rexit")]:
    for t in ["exact", "n2000", "n200"]:
        for a in ["sf", "hr", "ctl", "hrc", "hrp", "ctlp"]:
            D = L(run, a + suf + "_" + t)
            if D:
                extra = " | " + col(D, "kl_1_21") if "kl_1_21" in D[0]["eval"] else ""
                print(f"  {mode} {a} {t}: {col(D, 'kl_85_100')}{extra}")
for tag in ["hr-lam0.2-ode-rexit_exact", "hr-lam0.04-ode-rexit_exact"]:
    print(f"  paper {tag}: {col(L('run6', tag), 'kl_85_100')} | {col(L('run6', tag), 'kl_1_21')}")

print("\nPrefix DMD and Self Forcing + denoising loss with the hybrid's weight (run 7): KL 85-100 | KL 1-16 | variance of frame 1")
for t in ["exact", "n600", "n200"]:
    for run, a_ in [("run2", "sf"), ("run2", "hr"), ("run2", "ctl"), ("run7", "hrp"), ("run7", "ctlp")]:
        D = L(run, a_ + "_" + t)
        print(f"  {t} {a_} ({run}, weight {st.mean([d['lambda'] or 0 for d in D]):.3f}): {col(D, 'kl_85_100')} | {col(D, 'kl_1_16')} | {st.mean([d['eval']['var_per_frame'][0] for d in D]):.2f}")
print("\nPrefixes from the real score's own N sequences (run 8, hybrid's weight): KL 85-100 [seeds better than Self Forcing] | KL 1-16 | paired difference to Self Forcing")
for t in ["n200", "n600"]:
    sf = {d["seed"]: d["eval"]["kl_85_100"] for d in L("run2", "sf_" + t)}
    for run, a_ in [("run2", "hr"), ("run8", "hr-pool"), ("run2", "ctl"), ("run8", "ctl-pool")]:
        D = L(run, a_ + "_" + t)
        if D:
            diff = [d["eval"]["kl_85_100"] - sf[d["seed"]] for d in D]
            print(f"  {t} {a_}: {col(D, 'kl_85_100')} [{sum(x < 0 for x in diff)}/{len(D)}] | {col(D, 'kl_1_16')} | {st.mean(diff):+.3f} +- {st.stdev(diff):.3f}")
print("\nLate-frame statistics (variance 85-100 | one-step variance | lag-1 correlation)")
for run, tag in [("run2", "sf_exact"), ("run3", "hr-lam0.04_exact"), ("run3", "hr-lam0.2_exact"), ("run2", "hr_exact"), ("run2", "ctl_exact"),
                 ("run2", "sf_n200"), ("run3", "hr-lam0.2_n200"), ("run2", "hr_n200"), ("run6", "hr-lam5.0_n200")]:
    D = L(run, tag)
    print(f"  {tag}: {col(D, 'var_85_100')} | {col(D, 'one_step_var')} | {col(D, 'lag1_corr')}")


print("\nPaired differences cited in the text (mean +- s.d. over seeds, [seeds with a negative difference])")
def paired(ra, ta, rb, tb, key="kl_85_100"):
    A = {d["seed"]: d["eval"][key] for d in L(ra, ta)}; B = {d["seed"]: d["eval"][key] for d in L(rb, tb)}
    v = [A[s] - B[s] for s in sorted(A)]
    return f"{st.mean(v):+.4f} +- {st.stdev(v):.4f} [{sum(x < 0 for x in v)}/{len(v)}]"
for t in ["exact", "n2000", "n600", "n200"]:
    print(f"  {t}: hybrid - SF {paired('run2', 'hr_' + t, 'run2', 'sf_' + t)} | control - hybrid {paired('run2', 'ctl_' + t, 'run2', 'hr_' + t)}"
          f" | context only - SF {paired('run3', 'hrc_' + t, 'run2', 'sf_' + t)} | KL 1-16: hybrid - SF {paired('run2', 'hr_' + t, 'run2', 'sf_' + t, 'kl_1_16')}")
print(f"  all-step n200: hybrid - SF {paired('run4', 'hr-gall_n200', 'run4', 'sf-gall_n200')}")
print(f"  paper setting n200: hybrid - SF {paired('run5', 'hr-ode-rexit_n200', 'run5', 'sf-ode-rexit_n200')}")
print(f"  paper setting exact: control - hybrid {paired('run5', 'ctl-ode-rexit_exact', 'run5', 'hr-ode-rexit_exact')}")

d04 = [a_["eval"]["kl_85_100"] - b_["eval"]["kl_85_100"] for a_, b_ in zip(L("run3", "hr-lam0.04_exact"), L("run2", "sf_exact"))]
print(f"  exact, hybrid at 0.04x - SF: {st.mean(d04):+.4f} +- {st.stdev(d04):.4f} [{sum(x < 0 for x in d04)}/5 negative] | KL {col(L('run3', 'hr-lam0.04_exact'), 'kl_85_100')}")
D5 = L("run5", "ctl-ode-rexit_exact")
print("  paper setting, control, KL 85-100 after steps 1-4 (mean): " + " ".join(f"{st.mean([d['eval_by_exit'][str(e)]['kl_85_100'] for d in D5]):.2f}" for e in range(4)))

print("\nMean error per frame, closed-form real score: largest |mean| over the 100 frames and the 5 seeds; mean of frames 85-100 per seed")
for run, tag in [("run2", "sf_exact"), ("run2", "tf_exact"), ("run5", "sf-ode-rexit_exact")]:
    D = L(run, tag)
    print(f"  {tag}: {max(abs(v) for d in D for v in d['eval']['mean_per_frame']):.3f} | " + " ".join(f"{d['eval']['mean_85_100']:+.2f}" for d in D))

print("\nPaper setting, hybrid (1x), closed form: KL 85-100 when sampling stops after each step (mean over seeds | per-seed range)")
D = L("run5", "hr-ode-rexit_exact")
for e in range(4):
    v = [d["eval_by_exit"][str(e)]["kl_85_100"] for d in D]
    print(f"  stop after step {e + 1}: {st.mean(v):.2f} | {min(v):.2f} - {max(v):.2f}")

print("\nMoving MNIST: fraction of pixels above mid-grey in frame 1 and frame 64 (range over trainings), Frechet distance on frames 49-64")
for a_ in ["init", "sf", "hr", "ctl"]:
    D = [json.load(open(f)) for r in ("mm_run2", "mm_run3") for f in sorted(glob.glob(f"{root}/{r}/{a_}_s[0-9].json"))]
    i1 = [d["eval"]["fake"]["ink"][0] for d in D]; i64 = [d["eval"]["fake"]["ink"][-1] for d in D]; fd = [d["eval"]["fd"]["49_64"] for d in D]
    print(f"  {a_} ({len(D)} trainings): frame 1 {min(i1):.4f} - {max(i1):.4f} | frame 64 {min(i64):.4f} - {max(i64):.4f} | FD {min(fd):.1f} - {max(fd):.1f}")
    if a_ != "init":
        A = {d["seed"]: d["eval"]["fd"]["49_64"] for d in D[:3]}; B = {d["seed"]: d["eval"]["fd"]["49_64"] for d in D[3:]}
        print(f"     same seed, two trainings: largest FD change {max(abs(A[s] - B[s]) for s in A):.1f}")
d = json.load(open(f"{root}/mm_run2/sf_s0.json"))["eval"]["real"]["ink"]
print(f"  real video: frame 1 {d[0]:.4f}")
d = json.load(open(f"{root}/mm_eval1/reference.json"))["perturbed_real"]
print("  real video, perturbed (FD on frames 1-16): " + ", ".join(f"{k} {v['fd_real']['1_16']:.1f}" for k, v in d.items()))

print("\nCompute: process-hours recorded in the JSON files (several trainings shared one A40, so GPU-hours are lower)")
tot = 0
for r in sorted(glob.glob(f"{root}/run[0-9]*")) + sorted(glob.glob(f"{root}/mm_run[0-9]*")):
    sec = [json.load(open(f)).get("seconds", 0) for f in glob.glob(r + "/*.json")]
    print(f"  {r.split('/')[-1]}: {len(sec)} files, {sum(sec) / 3600:.1f} process-hours, {min(sec) / 60:.1f} - {max(sec) / 60:.1f} minutes each")

print("\nPaper setting, Self Forcing: variance of frame 1 by exit step (mean over seeds)")
D = L("run5", "sf-ode-rexit_exact")
for i, c in enumerate(D[0]["eval_curve"]):
    print(f"  it {c['it']}: " + " ".join(f"{st.mean([d['eval_curve'][i]['by_exit'][str(e)]['var_1'] for d in D]):.2f}" for e in range(4))
          + f" | KL 1-21 {ms([d['eval_curve'][i]['eval']['kl_1_21'] for d in D])}")
print("  final: " + " ".join(f"{st.mean([d['eval_by_exit'][str(e)]['var_1'] for d in D]):.2f}" for e in range(4)) + f" | KL 1-21 {col(D, 'kl_1_21')}")

print("\nReal-score error against the closed form (real samples | student samples)")
for t in ["n20000", "n200"]:
    e = [d["teacher_mse_vs_exact"] for d in L("run2", "sf_" + t)]
    print(f"  {t}: {st.mean([x['real'] for x in e]):.4f} | {st.mean([x['student'] for x in e]):.4f}")
n = len([f for f in glob.glob(f"{root}/run*/*_s[0-9].json") if "/init_" not in f])
print(f"\n{n} trainings, {sum(json.load(open(f))['seconds'] for f in glob.glob(f'{root}/run*/*_s[0-9].json')) / 3600:.1f} process-hours")
