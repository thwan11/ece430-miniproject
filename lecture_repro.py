"""Reproduces the numbers of Lecture 24, slides 7-10 (one-pixel toy video)."""
import json, math, sys, torch

def run(rho=0.95, b=0.05, s2=0.0, n=100000, frames=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    rho_s, s = rho / (1 + s2), math.sqrt(s2)
    sig, sig_s = math.sqrt(1 - rho ** 2), math.sqrt(1 - rho ** 2 / (1 + s2))
    x = torch.randn(n, generator=g); xh = x.clone(); err = {}
    for f in range(1, frames + 1):
        w = torch.randn(n, generator=g)
        x = rho * x + sig * w
        xh = rho_s * (xh + s * torch.randn(n, generator=g)) + b + sig_s * w
        if f in (10, 20, 100):
            err[f] = (xh - x).mean().item()
    return {"e10": err[10], "e20": err[20], "e100": err[100], "e_inf_theory": b / (1 - rho_s),
            "e10_theory": b * (1 - rho_s ** 10) / (1 - rho_s), "e20_theory": b * (1 - rho_s ** 20) / (1 - rho_s),
            "one_step_var": 1 - rho ** 2 / (1 + s2)}

if __name__ == "__main__":
    out = {"clean_context": [run(seed=s) for s in range(5)], "noisy_context_s2_0.1": [run(s2=0.1, seed=s) for s in range(5)]}
    for k, v in out.items():
        m = lambda key: sum(r[key] for r in v) / len(v)
        sd = lambda key: (sum((r[key] - m(key)) ** 2 for r in v) / (len(v) - 1)) ** 0.5
        print(f"{k}: e10 {m('e10'):.4f}+-{sd('e10'):.4f} (theory {v[0]['e10_theory']:.4f})  e20 {m('e20'):.4f}+-{sd('e20'):.4f} "
              f"(theory {v[0]['e20_theory']:.4f})  e100 {m('e100'):.4f}  e_inf {v[0]['e_inf_theory']:.4f}  one-step var {v[0]['one_step_var']:.4f}")
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "lecture_repro.json", "w"))
