"""Extended evaluation of the Moving MNIST students (run after mm.py).

For every model: (1) Frechet distance to real video and to teacher samples, (2) what a digit classifier sees per frame
(number of digits, confidence, whether the same digits stay through the clip), (3) pixel statistics, and
(4) prediction from real context: 8 real frames of held-out digits are given, the next 56 are generated and compared
with the true continuation (Moving MNIST dynamics are deterministic). reference.json holds the same numbers for real
video, for teacher samples, for simple prediction baselines, and for real video perturbed on purpose
(blurred, thickened, dimmed, one or three digits), which shows what each number is sensitive to.

Usage: python mm_eval.py --teacher T.pt --feat feat.pt --data D --out O --dim 256 --depth 6 --amp --models a.pt b.pt ...
"""
import argparse, json, math, os

import torch
import torch.nn.functional as Fn

import mm
from mm import H, FR, C, CTX, Net, Feat, frechet, gen_chunk, load_mnist, rollout, sample_clips, sample_teacher

RANGES = {"1_16": (0, 16), "17_32": (16, 32), "49_64": (48, 64)}
PRED_CTX = 8


def feats(feat, x):                                   # x (n,f,H,H) -> features (n*f,64), probabilities (n,f,10)
    n, f = x.shape[:2]
    fl = x.reshape(-1, H, H)
    out = [feat(fl[i:i + 4000]) for i in range(0, fl.shape[0], 4000)]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out]).sigmoid().view(n, f, 10)


def describe(feat, x, real_f, teach_f):
    """x (n,F,H,H). real_f: dict range -> real features. teach_f: teacher features of frames 1-16 (all pooled)."""
    F_ = x.shape[1]
    out = {"fd_real": {}, "fd_teacher": {}, "digits": {}, "two_digits": {}, "conf": {}, "same_digits": {}}
    f, p = feats(feat, x)
    f = f.view(x.shape[0], F_, -1)
    on = p > 0.5
    code = (on.long() * (2 ** torch.arange(10, device=x.device))).sum(-1)          # label set per frame
    modal = code.mode(1).values[:, None]
    for name, (a, b) in RANGES.items():
        if b > F_:
            continue
        fa = f[:, a:b].reshape(-1, f.shape[-1])
        if name in real_f:
            out["fd_real"][name] = frechet(fa, real_f[name])
        if teach_f is not None:
            out["fd_teacher"][name] = frechet(fa, teach_f)
        out["digits"][name] = on[:, a:b].float().sum(-1).mean().item()             # digits the classifier sees
        out["two_digits"][name] = (on[:, a:b].sum(-1) == 2).float().mean().item()
        out["conf"][name] = p[:, a:b].topk(2, -1).values.mean().item()            # mean of the two largest probabilities
        out["same_digits"][name] = (code[:, a:b] == modal).float().mean().item()  # frames showing the clip's usual digits
    out["ink"] = (x > 0).float().mean((0, 2, 3)).tolist()
    out["sharp"] = ((x[..., 1:, :] - x[..., :-1, :]).abs().mean((0, 2, 3)) + (x[..., :, 1:] - x[..., :, :-1]).abs().mean((0, 2, 3))).tolist()
    out["digits_per_frame"] = on.float().sum(-1).mean(0).tolist()
    return out


@torch.no_grad()
def predict(G, real, g, device):
    """Continue real[:, :PRED_CTX] to the length of real."""
    n, F_ = real.shape[:2]
    ch = [real[:, i:i + C] for i in range(0, PRED_CTX, C)]
    while len(ch) * C < F_:
        ctx = torch.cat(ch[-(CTX // C):], 1)
        ch.append(gen_chunk(G, ctx, n, g, device)[0])
    return torch.cat(ch, 1)[:, :F_]


def pred_error(pred, gt):
    mse = (((pred.clamp(-1, 1) - gt) / 2) ** 2).mean((0, 2, 3))                    # per frame, pixels in [0,1]
    rng = {"9_16": (8, 16), "17_32": (16, 32), "33_64": (32, 64)}
    return {"mse_per_frame": mse.tolist(), "mse": {k: mse[a:b].mean().item() for k, (a, b) in rng.items()},
            "psnr": {k: -10 * math.log10(mse[a:b].mean().item()) for k, (a, b) in rng.items()}}


def to_u8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True); ap.add_argument("--feat", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--dim", type=int, default=192); ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--n_pred", type=int, default=1000)
    ap.add_argument("--frames", type=int, default=64); ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    mm.AMP, mm.DIM, mm.DEPTH = a.amp, a.dim, a.depth
    dev = a.device
    os.makedirs(a.out, exist_ok=True)
    digits, _ = load_mnist(a.data, dev)
    test_digits, _ = load_mnist(a.data, dev, train=False)
    feat = Feat().to(dev); feat.load_state_dict(torch.load(a.feat, map_location=dev)); feat.eval().requires_grad_(False)
    g = torch.Generator(device=dev).manual_seed(4242)
    real = sample_clips(digits, a.n, a.frames, g, dev)
    real2 = sample_clips(digits, a.n, a.frames, g, dev)
    gt = sample_clips(test_digits, a.n_pred, a.frames, g, dev)                    # held-out digits for prediction
    rf = feats(feat, real)[0].view(a.n, a.frames, -1)
    real_f = {k: rf[:, x:y].reshape(-1, rf.shape[-1]) for k, (x, y) in RANGES.items()}

    ref_path = os.path.join(a.out, "reference.json")
    tpath = os.path.join(a.out, "teacher_feat.pt")
    if not os.path.exists(ref_path):
        teacher = Net().to(dev); teacher.load_state_dict(torch.load(a.teacher, map_location=dev)); teacher.eval()
        ts = torch.cat([sample_teacher(teacher, a.bs, g, dev) for _ in range(a.n // a.bs)])
        teach_f = feats(feat, ts)[0]
        torch.save(teach_f.cpu(), tpath)
        ref = {"real": describe(feat, real2, real_f, teach_f), "teacher": describe(feat, ts, real_f, None)}
        last = gt[:, PRED_CTX - 1:PRED_CTX].expand(-1, a.frames - PRED_CTX, -1, -1)
        ref["pred_copy_last"] = pred_error(torch.cat([gt[:, :PRED_CTX], last], 1), gt)
        ref["pred_black"] = pred_error(torch.cat([gt[:, :PRED_CTX], -torch.ones_like(last)], 1), gt)
        other = sample_clips(test_digits, a.n_pred, a.frames, g, dev)
        ref["pred_other_real"] = pred_error(torch.cat([gt[:, :PRED_CTX], other[:, PRED_CTX:]], 1), gt)
        r16 = real2[:, :FR]
        img = (r16 + 1) / 2
        pert = {"blur": Fn.avg_pool2d(img, 3, 1, 1), "thick": Fn.max_pool2d(img, 3, 1, 1), "dim": img * 0.6}
        for nd in (1, 3):
            mm.ND = nd; pert[f"{nd}_digits"] = (sample_clips(digits, a.n, FR, g, dev) + 1) / 2; mm.ND = 2
        ref["perturbed_real"] = {k: describe(feat, v * 2 - 1, {"1_16": real_f["1_16"]}, None) for k, v in pert.items()}
        json.dump(ref, open(ref_path, "w"))
        torch.save({"real": to_u8(real2[:16, :FR]), "teacher": to_u8(ts[:16])}, os.path.join(a.out, "reference_clips.pt"))
        print("reference", {k: round(v, 2) for k, v in ref["teacher"]["fd_real"].items()}, flush=True)
    teach_f = torch.load(tpath, map_location=dev)

    for path in a.models:
        tag = os.path.splitext(os.path.basename(path))[0]
        G = Net().to(dev); G.load_state_dict(torch.load(path, map_location=dev)); G.eval()
        gg = torch.Generator(device=dev).manual_seed(777)
        fake = torch.cat([rollout(G, a.bs, a.frames, gg, dev) for _ in range(a.n // a.bs)])
        res = describe(feat, fake, real_f, teach_f)
        pred = torch.cat([predict(G, gt[i:i + a.bs], gg, dev) for i in range(0, a.n_pred, a.bs)])
        res["pred"] = pred_error(pred, gt)
        res["pred_digits"] = describe(feat, pred, {}, None)["same_digits"]
        json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"))
        torch.save({"rollout": to_u8(fake[:16]), "pred": to_u8(pred[:8]), "gt": to_u8(gt[:8])}, os.path.join(a.out, tag + "_clips.pt"))
        print(tag, "FD real", {k: round(v, 1) for k, v in res["fd_real"].items()}, "FD teacher", {k: round(v, 1) for k, v in res["fd_teacher"].items()},
              "digits", {k: round(v, 2) for k, v in res["digits"].items()}, "pred mse", {k: round(v, 4) for k, v in res["pred"]["mse"].items()}, flush=True)


if __name__ == "__main__":
    main()
