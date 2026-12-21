"""How good is the Moving MNIST teacher, and is its sampler or its score the limit?
(1) samples with 50 / 100 / 200 Euler steps: pixel statistics and Frechet distance to real;
(2) denoising error of the teacher on real video per noise level, next to the error of the trivial predictor
    (the mean real frame) at the same level, so the numbers have a scale;
(3) per-pixel variance across samples in frame 1 (teacher vs real).
Usage: python mm_teacher_check.py --teacher T.pt --feat feat.pt --data D --out O --dim 256 --depth 6 --amp"""
import argparse, json, os
import torch
import mm
from mm import H, FR, Net, Feat, frechet, load_mnist, sample_clips, sample_teacher
from mm_eval import feats

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    for k in ["teacher", "feat", "data", "out"]: ap.add_argument("--" + k, required=True)
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--dim", type=int, default=192); ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    mm.AMP, mm.DIM, mm.DEPTH = a.amp, a.dim, a.depth
    dev = "cuda"; os.makedirs(a.out, exist_ok=True)
    digits, _ = load_mnist(a.data, dev)
    feat = Feat().to(dev); feat.load_state_dict(torch.load(a.feat, map_location=dev)); feat.eval()
    T = Net().to(dev); T.load_state_dict(torch.load(a.teacher, map_location=dev)); T.eval()
    g = torch.Generator(device=dev).manual_seed(31)
    real, real2 = sample_clips(digits, a.n, FR, g, dev), sample_clips(digits, a.n, FR, g, dev)
    rf = feats(feat, real)[0]
    def stats(x):
        return {"fd_real": frechet(feats(feat, x)[0], rf), "ink": (x > 0).float().mean().item(), "mean": x.mean().item(), "std": x.std().item(),
                "sharp": ((x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()).item(),
                "frac_mid": ((x > -0.6) & (x < 0.6)).float().mean().item(),          # grey pixels: blur
                "var_f1": x[:, 0].var(0).mean().item()}
    out = {"real": stats(real2), "samples": {}, "denoise": {}}
    for steps in (50, 100, 200):
        x = torch.cat([sample_teacher(T, 250, g, dev, steps=steps) for _ in range(a.n // 250)])
        out["samples"][steps] = stats(x)
        if steps == 200:
            mm.save_png(os.path.join(a.out, "teacher_200steps.png"), x[:8])
        print(steps, {k: round(v, 4) for k, v in out["samples"][steps].items()}, flush=True)
    mean_frame = real.mean((0, 1), keepdim=True)
    for sig in (0.1, 0.3, 0.5, 0.625, 0.8333, 0.9375):
        errs, triv = [], []
        for i in range(0, a.n, 250):
            x = real[i:i + 250]; eps = torch.randn(x.shape, device=dev, generator=g)
            mu = T.mu((1 - sig) * x + sig * eps, torch.full((x.shape[0], 1), sig, device=dev))
            errs.append(((mu - x) ** 2).mean().item()); triv.append(((mean_frame - x) ** 2).mean().item())
        out["denoise"][sig] = {"teacher_mse": sum(errs) / len(errs), "mean_frame_mse": sum(triv) / len(triv)}
        print("sigma", sig, out["denoise"][sig], flush=True)
    print("real", {k: round(v, 4) for k, v in out["real"].items()})
    json.dump(out, open(os.path.join(a.out, "teacher_check.json"), "w"))

if __name__ == "__main__":
    main()
