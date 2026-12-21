"""Toy video (one pixel per frame, Gaussian AR(1)) for Self Forcing vs hybrid rollout.

Mirrors the few-step causal student + DMD setup of Self Forcing at toy scale:
  video  = K chunks of C frames, x_sigma = (1-sigma) x + sigma eps (flow matching)
  student G(z, step | previous chunk) predicts the velocity, 4 denoising steps per chunk
  teacher = posterior mean of the clean video (closed form, or a network trained on N videos)
  critic  = online network trained on student samples (the "fake score")
Arms:  sf (pure self-rollout), hr (real-derived prefix + self-rollout suffix), tf (real past + DMD),
       ctl (same prefix denoising loss as hr, but the rollout does not start from the prefix)
"""
import argparse, json, math, os, time
import torch, torch.nn as nn

RHO, C, K = 0.95, 3, 7                      # 21 training frames = 7 chunks of 3
T = C * K
SIG = [1.0, 0.9375, 0.8333333, 0.625]       # student schedule (Self Forcing: 1000/750/500/250, shift 5)
SIG_P = SIG[-1]                             # prefix noise level = last student step
K_CHOICES = [1, 2, 4]                                                   # prefix length in chunks (3, 6, 12 frames)
GRAD = "last"          # "last": gradient through the exit step only; "all": through every denoising step
POOL = None                                                             # set by --prefix_data teacher
PREFIX_ARMS = ("hr", "ctl", "hrc", "hrp", "ctlp")                       # arms that draw a prefix length
EXIT = "last"                               # "last": all 4 steps, gradient through the last one; "random": Self Forcing's random exit step


def cov(n, device):
    i = torch.arange(n, device=device, dtype=torch.float64)
    return RHO ** (i[:, None] - i[None, :]).abs()


def sample_real(n, frames, gen, device):
    x = torch.empty(n, frames, device=device)
    x[:, 0] = torch.randn(n, device=device, generator=gen)
    s = math.sqrt(1 - RHO ** 2)
    for f in range(1, frames):
        x[:, f] = RHO * x[:, f - 1] + s * torch.randn(n, device=device, generator=gen)
    return x


class MLP(nn.Module):
    def __init__(self, i, o, h=256, depth=3):
        super().__init__()
        layers, d = [], i
        for _ in range(depth):
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, o))

    def forward(self, x):
        return self.net(x)


class Student(nn.Module):
    """Velocity prediction for one chunk given the previous chunk (the toy 'KV cache')."""

    def __init__(self):
        super().__init__()
        self.f = MLP(C + C + 1 + len(SIG), C)

    def x0(self, z, step, ctx):
        n = z.shape[0]
        if ctx is None:
            ctx, has = torch.zeros_like(z), torch.zeros(n, 1, device=z.device)
        else:
            has = torch.ones(n, 1, device=z.device)
        oh = torch.zeros(n, len(SIG), device=z.device)
        oh[:, step] = 1
        v = self.f(torch.cat([z, ctx, has, oh], 1))
        return z - SIG[step] * v, v


class ExactTeacher:
    """E[x | y_sigma] for x ~ N(0, Sigma), y_sigma = (1-sigma) x + sigma eps."""

    def __init__(self, device):
        lam, U = torch.linalg.eigh(cov(T, device))
        self.lam, self.U = lam.float(), U.float()

    @torch.no_grad()
    def mu(self, y, sig):                                   # y (n,T), sig (n,1)
        w = (1 - sig) * self.lam / ((1 - sig) ** 2 * self.lam + sig ** 2)
        return ((y @ self.U) * w) @ self.U.T


class NetTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = MLP(T + 1, T, h=512)

    def v(self, y, sig):
        return self.f(torch.cat([y, sig], 1))

    @torch.no_grad()
    def mu(self, y, sig):
        return y - sig * self.v(y, sig)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = MLP(T + 1 + T, T, h=512)

    def v(self, y, sig, rho):
        return self.f(torch.cat([y, sig, rho], 1))

    def mu(self, y, sig, rho):
        return y - sig * self.v(y, sig, rho)


def train_teacher(n_data, seed, device, steps=8000, bs=512):
    g = torch.Generator(device=device).manual_seed(1000 + seed)
    torch.manual_seed(1000 + seed)
    data = sample_real(n_data, T, g, device)
    net = NetTeacher().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x = data[torch.randint(0, n_data, (bs,), device=device, generator=g)]
        sig = 0.02 + 0.96 * torch.rand(bs, 1, device=device, generator=g)
        eps = torch.randn(bs, T, device=device, generator=g)
        loss = ((net.v((1 - sig) * x + sig * eps, sig) - (eps - x)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net


def pretrain_student(seed, device, steps=4000, bs=1024):
    """Teacher-forcing flow matching at the four student levels: the common initial weights."""
    g = torch.Generator(device=device).manual_seed(2000 + seed)
    torch.manual_seed(2000 + seed)
    net = Student().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x = sample_real(bs, 2 * C, g, device)
        first = torch.rand(1, generator=g, device=device).item() < 0.15
        tgt, ctx = (x[:, :C], None) if first else (x[:, C:], x[:, :C])
        step = int(torch.randint(0, len(SIG), (1,), generator=g, device=device))
        eps = torch.randn(bs, C, device=device, generator=g)
        _, v = net.x0((1 - SIG[step]) * tgt + SIG[step] * eps, step, ctx)
        loss = ((v - (eps - tgt)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net


def pretrain_student_ode(seed, device, steps=4000, bs=1024, n_ode=48):
    """ODE initialization as in CausVid / Self Forcing: every student step regresses the endpoint of the
    teacher's probability-flow ODE from the trajectory point at its own noise level (closed-form teacher)."""
    g = torch.Generator(device=device).manual_seed(2500 + seed)
    torch.manual_seed(2500 + seed)
    teacher = ExactTeacher(device)
    grid = sorted(set([i / n_ode for i in range(n_ode + 1)] + SIG), reverse=True)
    net = Student().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        with torch.no_grad():
            y, traj = torch.randn(bs, T, device=device, generator=g), {}
            for a, b in zip(grid[:-1], grid[1:]):
                if a in SIG:
                    traj[SIG.index(a)] = y
                y = y + (b - a) * (y - teacher.mu(y, torch.full((bs, 1), a, device=device))) / a
        i = int(torch.randint(0, K, (1,), generator=g, device=device))
        step = int(torch.randint(0, len(SIG), (1,), generator=g, device=device))
        ctx = None if i == 0 else y[:, (i - 1) * C:i * C]
        x0, _ = net.x0(traj[step][:, i * C:(i + 1) * C], step, ctx)
        loss = ((x0 - y[:, i * C:(i + 1) * C]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net


def gen_chunk(G, n, ctx, g, device, exit_step=None):
    """Few-step generation of one chunk from noise. Gradient only through the exit step."""
    last = len(SIG) - 1 if exit_step is None else exit_step
    z = torch.randn(n, C, device=device, generator=g)
    for s in range(last + 1):
        if s < last:
            with torch.set_grad_enabled(GRAD == "all" and torch.is_grad_enabled()):
                x0, _ = G.x0(z, s, ctx)
                z = (1 - SIG[s + 1]) * x0 + SIG[s + 1] * torch.randn(n, C, device=device, generator=g)
        else:
            x0, _ = G.x0(z, s, ctx)
    return x0


def build_sample(G, arm, k, n, g, device, train=True):
    """Returns y (n,T), rho (n,T), dmd mask (T,), denoising loss (or None), and for arm hrp the
    sample [prefix with gradient, suffix detached] used for the prefix DMD term (else None).

    hr   real-derived prefix as context, denoising loss on the prefix, DMD on the suffix
    ctl  self-rollout, denoising loss on the prefix positions, DMD on the suffix
    hrc  real-derived prefix as context, no loss on the prefix, DMD on the suffix
    hrp  hr plus a DMD term on the prefix
    ctlp self-rollout with DMD on every chunk (Self Forcing) plus the denoising loss
    """
    rho = torch.zeros(n, T, device=device)
    mask = torch.ones(T, device=device)
    chunks, den, ctx, pref, yp = [], None, None, [], None
    ex_batch = None
    if arm == "tf" or k > 0:
        if POOL is not None and arm != "tf":   # prefixes only from the sequences the real score was trained on
            real = POOL[torch.randint(0, POOL.shape[0], (n,), device=device, generator=g)]
        else:
            real = sample_real(n, T, g, device)
    else:
        real = None
    if arm in PREFIX_ARMS and k > 0:
        dens = []
        for i in range(k):
            xi = real[:, i * C:(i + 1) * C]
            eps = torch.randn(n, C, device=device, generator=g)
            xh, v = G.x0((1 - SIG_P) * xi + SIG_P * eps, len(SIG) - 1, ctx)
            dens.append(((v - (eps - xi)) ** 2).mean())
            chunks.append(xh.detach())
            pref.append(xh)
            ctx = xh.detach()
        den = None if arm == "hrc" else torch.stack(dens).mean()
        mask[:k * C] = 0
        if arm in ("hr", "hrp", "hrc"):
            rho[:, :k * C] = 1
        else:                       # control: same denoising loss, but the prefix is not used as the past
            chunks, ctx = [], None
            if arm == "ctlp":
                mask[:] = 1
    for i in range(len(chunks), K):
        if train and EXIT == "random":                # as in the paper and its code: one exit step per batch, all chunks
            if ex_batch is None:
                ex_batch = int(torch.randint(0, len(SIG), (1,), generator=g, device=device))
            ex = ex_batch
        else:
            ex = None
        if arm == "tf":
            ctx = None if i == 0 else real[:, (i - 1) * C:i * C]
        xt = gen_chunk(G, n, ctx, g, device, ex)
        chunks.append(xt)
        ctx = xt.detach()
    if arm == "hrp" and k > 0:
        yp = torch.cat(pref + [c.detach() for c in chunks[k:]], 1)
    return torch.cat(chunks, 1), rho, mask, den, yp


def dmd_loss(y, rho, mask, teacher, critic, g):
    n = y.shape[0]
    sig = 0.02 + 0.96 * torch.rand(n, 1, device=y.device, generator=g)
    eps = torch.randn(n, T, device=y.device, generator=g)
    with torch.no_grad():
        ys = (1 - sig) * y + sig * eps
        mu_t, mu_c = teacher.mu(ys, sig), critic.mu(ys, sig, rho)
        norm = ((y - mu_t).abs() * mask).sum(1, keepdim=True) / mask.sum()
        grad = (mu_c - mu_t) / norm.clamp_min(1e-2) * mask
    return 0.5 * ((y - (y - grad).detach()) ** 2).sum(1).mean() / T


def critic_loss(y, rho, mask, critic, g):
    n = y.shape[0]
    sig = 0.02 + 0.96 * torch.rand(n, 1, device=y.device, generator=g)
    eps = torch.randn(n, T, device=y.device, generator=g)
    v = critic.v((1 - sig) * y + sig * eps, sig, rho)
    return (((v - (eps - y)) ** 2) * mask).sum(1).mean() / T


def draw_k(arm, g, device):
    if arm not in PREFIX_ARMS or torch.rand(1, generator=g, device=device).item() < 0.5:
        return 0
    return K_CHOICES[int(torch.randint(0, len(K_CHOICES), (1,), generator=g, device=device))]


def grad_norm(loss, params):
    gs = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return math.sqrt(sum((x ** 2).sum().item() for x in gs if x is not None))


def calibrate_lambda(G, teacher, seed, device, bs, warm=100):
    """lambda = 0.5 / median(|grad L_den| / |grad L_DMD^S|), after a critic-only warm-up."""
    g = torch.Generator(device=device).manual_seed(3000 + seed)
    torch.manual_seed(3000 + seed)
    critic = Critic().to(device)
    opt = torch.optim.Adam(critic.parameters(), 1e-3)
    for _ in range(warm):
        with torch.no_grad():
            y, rho, mask, _, _ = build_sample(G, "sf", 0, bs, g, device)
        loss = critic_loss(y, rho, mask, critic, g)
        opt.zero_grad(); loss.backward(); opt.step()
    params, rs = list(G.parameters()), []
    for k in K_CHOICES * 6:
        _, _, _, den, _ = build_sample(G, "hr", k, bs, g, device)
        y, rho, _, _, _ = build_sample(G, "sf", 0, bs, g, device)
        mask = torch.ones(T, device=device); mask[:k * C] = 0
        gd = grad_norm(den, params)
        cal = dmd_loss(y, rho, mask, teacher, critic, g)
        rs.append(gd / max(grad_norm(cal, params), 1e-12))
    rs.sort()
    return 0.5 / (0.5 * (rs[8] + rs[9])), rs


@torch.no_grad()
def rollout(G, n, frames, g, device, bs=20000, exit_step=None):
    out = []
    for a in range(0, n, bs):
        m, ctx, ch = min(bs, n - a), None, []
        for _ in range(math.ceil(frames / C)):
            ctx = gen_chunk(G, m, ctx, g, device, exit_step)
            ch.append(ctx)
        out.append(torch.cat(ch, 1)[:, :frames])
    return torch.cat(out)


def gauss_kl(x, device):
    """KL( N(mean,cov of x) || N(0, Sigma_true) )."""
    x = x.double(); d = x.shape[1]
    m, S, P = x.mean(0), torch.cov(x.T), cov(d, device)
    Pi = torch.linalg.inv(P)
    return 0.5 * (torch.trace(Pi @ S) + m @ Pi @ m - d + torch.logdet(P) - torch.logdet(S)).item()


@torch.no_grad()
def evaluate(G, seed, device, n=20000, frames=100):
    g = torch.Generator(device=device).manual_seed(9000 + seed)
    x = rollout(G, n, frames, g, device)
    late, a, b = x[:, 84:100], x[:, 84:99].reshape(-1), x[:, 85:100].reshape(-1)
    va, vb, cab = a.var().item(), b.var().item(), ((a - a.mean()) * (b - b.mean())).mean().item()
    ref = sample_real(n, frames, g, device)
    return {
        "kl_85_100": gauss_kl(late, device), "kl_1_16": gauss_kl(x[:, :16], device), "kl_1_21": gauss_kl(x[:, :21], device),
        "kl_floor_real": gauss_kl(ref[:, 84:100], device),
        "var_85_100": late.var(0).mean().item(), "mean_85_100": late.mean().item(),
        "lag1_corr": cab / math.sqrt(va * vb), "one_step_var": vb - cab ** 2 / va,
        "var_per_frame": x.var(0).tolist(), "mean_per_frame": x.mean(0).tolist(),
    }


@torch.no_grad()
def evaluate_by_exit(G, seed, device, n=20000, frames=100):
    """Rollouts that stop every chunk at a fixed denoising step: what each exit step produces on its own."""
    out = {}
    for s in range(len(SIG)):
        g = torch.Generator(device=device).manual_seed(9700 + seed)
        x = rollout(G, n, frames, g, device, exit_step=s)
        out[str(s)] = {"var_1": x[:, 0].var().item(), "var_85_100": x[:, 84:100].var(0).mean().item(),
                       "kl_85_100": gauss_kl(x[:, 84:100], device)}
    return out


@torch.no_grad()
def teacher_error(teacher, exact, G, seed, device, n=20000):
    """MSE of the teacher's posterior mean against the closed form, at real and at student samples."""
    g = torch.Generator(device=device).manual_seed(9500 + seed)
    out = {}
    for name, y in (("real", sample_real(n, T, g, device)), ("student", rollout(G, n, T, g, device))):
        sig = 0.02 + 0.96 * torch.rand(n, 1, device=device, generator=g)
        ys = (1 - sig) * y + sig * torch.randn(n, T, device=device, generator=g)
        out[name] = ((teacher.mu(ys, sig) - exact.mu(ys, sig)) ** 2).mean().item()
    return out


def get_teacher(name, seed, cache, device):
    if name == "exact":
        return ExactTeacher(device)
    path = os.path.join(cache, f"teacher_{name}_s{seed}.pt")
    if os.path.exists(path):
        net = NetTeacher().to(device); net.load_state_dict(torch.load(path, map_location=device))
    else:
        net = train_teacher(int(name[1:]), seed, device); torch.save(net.state_dict(), path)
    return net.eval().requires_grad_(False)


def get_init(seed, cache, device, kind="tf"):
    path = os.path.join(cache, f"init_s{seed}.pt" if kind == "tf" else f"init_{kind}_s{seed}.pt")
    net = Student().to(device)
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location=device))
    else:
        net = pretrain_student(seed, device) if kind == "tf" else pretrain_student_ode(seed, device); torch.save(net.state_dict(), path)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["sf", "hr", "ctl", "hrc", "hrp", "ctlp", "tf", "init"], required=True)
    ap.add_argument("--teacher", default="exact")            # exact | n20000 | n2000 | n600 | n200
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=20000)       # critic updates; generator every 5th
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr_g", type=float, default=1e-4)
    ap.add_argument("--lr_c", type=float, default=5e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=None)         # override the calibrated weight
    ap.add_argument("--lam_scale", type=float, default=1.0)    # multiply the calibrated weight
    ap.add_argument("--exit", choices=["last", "random"], default="last")
    ap.add_argument("--eval_at", default="")                   # comma-separated iterations for intermediate evaluation
    ap.add_argument("--init", choices=["tf", "ode"], default="tf")
    ap.add_argument("--grad", choices=["last", "all"], default="last")
    ap.add_argument("--prefix_data", choices=["fresh", "teacher"], default="fresh")  # teacher: the N sequences of the learned real score
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    global EXIT, GRAD
    EXIT, GRAD = a.exit, a.grad
    dev, cache = a.device, a.cache or os.path.join(a.out, "cache")
    os.makedirs(cache, exist_ok=True)
    tag = f"{a.arm}{'' if a.lam_scale == 1.0 else '-lam' + str(a.lam_scale)}{'' if a.init == 'tf' else '-' + a.init}{ {'last': '', 'random': '-rexit'}[a.exit] }{'' if a.grad == 'last' else '-gall'}{'' if a.prefix_data == 'fresh' else '-pool'}_{a.teacher}_s{a.seed}"
    t0 = time.time()
    G = get_init(a.seed, cache, dev, a.init)
    exact = ExactTeacher(dev)
    res = {"arm": a.arm, "teacher": a.teacher, "seed": a.seed, "args": vars(a)}
    if a.arm != "init":
        teacher = get_teacher(a.teacher, a.seed, cache, dev)
        lam = 0.0
        if a.arm in ("hr", "ctl", "hrp", "ctlp"):
            lam, rs = calibrate_lambda(G, teacher, a.seed, dev, a.bs)   # every arm uses the hybrid's weight
            res["lambda_calibrated"], res["lambda_ratios"] = lam, rs
            lam = a.lam if a.lam is not None else lam * a.lam_scale
        res["lambda"] = lam
        if a.prefix_data == "teacher":
            assert a.teacher != "exact"
            global POOL                          # same generator and call as the first lines of train_teacher
            POOL = sample_real(int(a.teacher[1:]), T, torch.Generator(device=dev).manual_seed(1000 + a.seed), dev)
            res["pool_sum"] = POOL.double().sum().item()
        g = torch.Generator(device=dev).manual_seed(4000 + a.seed)
        torch.manual_seed(4000 + a.seed)
        critic = Critic().to(dev)
        ema = Student().to(dev); ema.load_state_dict(G.state_dict())
        og = torch.optim.Adam(G.parameters(), a.lr_g, betas=(0.0, 0.999))
        oc = torch.optim.Adam(critic.parameters(), a.lr_c, betas=(0.0, 0.999))
        log, curve = [], []
        eval_at = {int(x) for x in a.eval_at.split(",") if x}
        for it in range(a.iters):
            with torch.no_grad():
                y, rho, mask, _, _ = build_sample(G, a.arm, draw_k(a.arm, g, dev), a.bs, g, dev)
            lc = critic_loss(y, rho, mask, critic, g)
            if a.arm == "hrp" and mask.min() == 0:
                lc = lc + critic_loss(y, rho, 1 - mask, critic, g)
            oc.zero_grad(); lc.backward(); oc.step()
            if it % 5 == 4:
                k = draw_k(a.arm, g, dev)
                y, rho, mask, den, yp = build_sample(G, a.arm, k, a.bs, g, dev)
                ld = dmd_loss(y, rho, mask, teacher, critic, g)
                if yp is not None:
                    ld = ld + dmd_loss(yp, rho, 1 - mask, teacher, critic, g)
                loss = ld + (lam * den if den is not None else 0.0)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at iteration {it}")
                og.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), 10.0)
                og.step()
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), G.parameters()):
                        pe.lerp_(p, 1 - a.ema)
            if (it + 1) in eval_at:
                curve.append({"it": it + 1, "eval": {k: v for k, v in evaluate(ema, a.seed, dev).items() if "per_frame" not in k},
                              "by_exit": evaluate_by_exit(ema, a.seed, dev)})
            if it % 1000 == 999:
                log.append({"it": it + 1, "critic": lc.item(), "dmd": ld.item(),
                            "den": None if den is None else den.item()})
        res["log"], res["eval_curve"] = log, curve
        if a.teacher != "exact":
            res["teacher_mse_vs_exact"] = teacher_error(teacher, exact, ema, a.seed, dev)
        G = ema
    res["eval"] = evaluate(G, a.seed, dev)
    res["eval_by_exit"] = evaluate_by_exit(G, a.seed, dev)
    res["seconds"] = time.time() - t0
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(res, f)
    e = res["eval"]
    print(f"{tag}: KL85-100 {e['kl_85_100']:.4f} (floor {e['kl_floor_real']:.4f}) var {e['var_85_100']:.3f} "
          f"corr {e['lag1_corr']:.4f} one-step var {e['one_step_var']:.4f} lam {res.get('lambda')} {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
