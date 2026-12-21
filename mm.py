"""Moving MNIST version of the toy experiment (32x32, 16 frames, chunks of 2 frames).

One small patch transformer is used three ways: the bidirectional teacher (real score), the critic
(fake score) and the causal few-step student. The student never needs an attention mask: its input
is [clean past frames, noisy current chunk], so it is causal by construction.
"""
import argparse, gzip, json, math, os, struct, time, urllib.request, zlib

import torch
import torch.nn as nn
import torch.nn.functional as Fn

H, P, FR, C = 32, 4, 16, 2            # frame size, patch size, training frames, frames per chunk
K = FR // C                           # chunks per training window
NT = (H // P) ** 2                    # tokens per frame
DG, ND = 14, 2                        # digit size after downscaling, digits per clip
SIG = [1.0, 0.9375, 0.8333333, 0.625]  # student noise levels (same as the 1-D toy)
SIG_P = SIG[-1]
K_CHOICES = [1, 2, 4]                 # prefix lengths in chunks
CTX = FR - C                          # past frames kept when rolling out beyond the window
DIM, DEPTH = 192, 4                   # network width and depth (set by --dim, --depth)
AMP = False                           # bfloat16 autocast in the network (set by --amp)
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"


# ---------------------------------------------------------------- data
def load_mnist(root, device, train=True):
    os.makedirs(root, exist_ok=True)
    names = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz") if train else \
            ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
    out = []
    for nm in names:
        path = os.path.join(root, nm)
        if not os.path.exists(path):
            urllib.request.urlretrieve(MNIST_URL + nm, path)
        raw = gzip.open(path, "rb").read()
        if "images" in nm:
            n = struct.unpack(">IIII", raw[:16])[1]
            out.append(torch.frombuffer(bytearray(raw[16:]), dtype=torch.uint8).view(n, 28, 28))
        else:
            out.append(torch.frombuffer(bytearray(raw[8:]), dtype=torch.uint8).long())
    img = out[0].float().div(255).to(device)
    small = Fn.interpolate(img[:, None], size=(DG, DG), mode="bilinear", antialias=True)[:, 0].clamp(0, 1)
    return small, out[1].to(device)


def sample_clips(digits, n, frames, g, device, return_idx=False):
    """Two digits bouncing in a 32x32 frame, speed 2 px/frame. Values in [-1, 1]. Shape (n, frames, H, H)."""
    idx = torch.randint(0, digits.shape[0], (n, ND), generator=g, device=device)
    lim = H - DG
    pos = torch.rand(n, ND, 2, generator=g, device=device) * lim
    ang = torch.rand(n, ND, generator=g, device=device) * 2 * math.pi
    vel = 2.0 * torch.stack([ang.cos(), ang.sin()], -1)
    canvas = torch.zeros(n, frames, H, H, device=device)
    ar, bi = torch.arange(DG, device=device), torch.arange(n, device=device)[:, None, None]
    for t in range(frames):
        for d in range(ND):
            p = pos[:, d].round().long().clamp(0, lim)
            ys, xs = p[:, 1, None, None] + ar[None, :, None], p[:, 0, None, None] + ar[None, None, :]
            canvas[bi, t, ys, xs] = torch.maximum(canvas[bi, t, ys, xs], digits[idx[:, d]])
        pos = pos + vel
        over, under = pos > lim, pos < 0
        pos = torch.where(over, 2 * lim - pos, pos)
        pos = torch.where(under, -pos, pos)
        vel = torch.where(over | under, -vel, vel)
    x = canvas * 2 - 1
    return (x, idx) if return_idx else x


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, h):
        a = self.n1(h)
        h = h + self.attn(a, a, a, need_weights=False)[0]
        return h + self.mlp(self.n2(h))


class Net(nn.Module):
    """Velocity prediction for a clip. x (n,f,H,H), sig (n,f) per-frame noise level, rho (n,f) optional flag."""

    def __init__(self, dim=None, depth=None, heads=4, frames=FR):
        super().__init__()
        dim, depth = dim or DIM, depth or DEPTH
        self.dim = dim
        self.inp = nn.Linear(P * P, dim)
        self.sig = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.flag = nn.Embedding(2, dim)
        self.pos_s = nn.Parameter(torch.randn(NT, dim) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(frames, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, P * P)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, sig, rho=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP and x.is_cuda):
            return self._forward(x, sig, rho).float()

    def _forward(self, x, sig, rho=None):
        n, f = x.shape[:2]
        tok = x.view(n, f, H // P, P, H // P, P).permute(0, 1, 2, 4, 3, 5).reshape(n, f, NT, P * P)
        fr = torch.exp(torch.linspace(0, math.log(1000.0), 32, device=x.device))
        se = sig[..., None] * fr
        e = self.sig(torch.cat([se.sin(), se.cos()], -1))                      # (n,f,dim)
        if rho is not None:
            e = e + self.flag(rho.long())
        h = self.inp(tok) + e[:, :, None] + self.pos_s + self.pos_t[:f, None]
        h = h.reshape(n, f * NT, self.dim)
        for b in self.blocks:
            h = b(h)
        v = self.out(self.norm(h)).view(n, f, H // P, H // P, P, P).permute(0, 1, 2, 4, 3, 5)
        return v.reshape(n, f, H, H)

    def mu(self, y, sig, rho=None):
        """Posterior mean E[x | y_sigma] for a uniform noise level sig (n,1)."""
        return y - sig[:, :, None, None] * self.forward(y, sig.expand(-1, y.shape[1]), rho)


def ema_update(ema, net, decay):
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.lerp_(p, 1 - decay)


# ---------------------------------------------------------------- teacher
def train_teacher(digits, seed, device, steps, bs, log=None, lr=3e-4):
    g = torch.Generator(device=device).manual_seed(1000 + seed)
    torch.manual_seed(1000 + seed)
    net, ema = Net().to(device), Net().to(device)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.03)
    t0 = time.time()
    for it in range(steps):
        x = sample_clips(digits, bs, FR, g, device)
        sig = 0.02 + 0.96 * torch.rand(bs, 1, device=device, generator=g)
        eps = torch.randn(x.shape, device=device, generator=g)
        s4 = sig[:, :, None, None]
        v = net((1 - s4) * x + s4 * eps, sig.expand(-1, FR))
        loss = ((v - (eps - x)) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step(); ema_update(ema, net, 0.999)
        if it % 500 == 499:
            msg = f"teacher it {it + 1} loss {loss.item():.4f} {time.time() - t0:.0f}s"
            print(msg, flush=True)
            if log is not None:
                log.append({"it": it + 1, "loss": loss.item()})
    return ema


@torch.no_grad()
def sample_teacher(net, n, g, device, steps=50):
    """Euler sampling of the probability-flow ODE from noise."""
    y = torch.randn(n, FR, H, H, device=device, generator=g)
    grid = torch.linspace(1, 0, steps + 1).tolist()
    for a, b in zip(grid[:-1], grid[1:]):
        sig = torch.full((n, FR), a, device=device)
        y = y + (b - a) * net(y, sig)
    return y


# ---------------------------------------------------------------- student
def gen_chunk(G, ctx, n, g, device, x_noisy=None):
    """Few-step generation of one chunk given clean past frames ctx (n,m,H,H) or None.
    All four steps are run; the gradient flows through the last step only.
    If x_noisy is given, only the last step is applied to it (used for the real-derived prefix)."""
    if ctx is not None and ctx.shape[1] > CTX:
        ctx = ctx[:, -CTX:]
    m = 0 if ctx is None else ctx.shape[1]
    z = torch.randn(n, C, H, H, device=device, generator=g) if x_noisy is None else x_noisy
    steps = range(len(SIG)) if x_noisy is None else [len(SIG) - 1]
    for s in steps:
        last = s == len(SIG) - 1
        with torch.set_grad_enabled(last and torch.is_grad_enabled()):
            inp = z if ctx is None else torch.cat([ctx, z], 1)
            sig = torch.zeros(n, m + C, device=device); sig[:, m:] = SIG[s]
            v = G(inp, sig)[:, m:]
            x0 = z - SIG[s] * v
            if not last:
                z = (1 - SIG[s + 1]) * x0 + SIG[s + 1] * torch.randn(x0.shape, device=device, generator=g)
    return x0, v


def pretrain_student(digits, teacher, seed, device, steps, bs):
    """Teacher forcing at the four student levels, starting from the teacher weights: the common initial weights."""
    g = torch.Generator(device=device).manual_seed(2000 + seed)
    torch.manual_seed(2000 + seed)
    net = Net().to(device); net.load_state_dict(teacher.state_dict())
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=0.0)
    for it in range(steps):
        x = sample_clips(digits, bs, FR, g, device)
        i = int(torch.randint(0, K, (1,), generator=g, device=device))
        s = int(torch.randint(0, len(SIG), (1,), generator=g, device=device))
        tgt, ctx = x[:, i * C:(i + 1) * C], (None if i == 0 else x[:, :i * C])
        eps = torch.randn(tgt.shape, device=device, generator=g)
        z = (1 - SIG[s]) * tgt + SIG[s] * eps
        inp = z if ctx is None else torch.cat([ctx, z], 1)
        sig = torch.zeros(bs, i * C + C, device=device); sig[:, i * C:] = SIG[s]
        loss = ((net(inp, sig)[:, i * C:] - (eps - tgt)) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if it % 500 == 499:
            print(f"init it {it + 1} loss {loss.item():.4f}", flush=True)
    return net


def build_sample(G, digits, arm, k, n, g, device):
    """Returns y (n,FR,H,H), rho (n,FR), mask (FR,), denoising loss or None. Arms: sf, hr, ctl (see toy.py)."""
    rho = torch.zeros(n, FR, device=device)
    mask = torch.ones(FR, device=device)
    chunks, den, ctx = [], None, None
    if arm in ("hr", "ctl") and k > 0:
        real = sample_clips(digits, n, FR, g, device)
        dens = []
        for i in range(k):
            xi = real[:, i * C:(i + 1) * C]
            eps = torch.randn(xi.shape, device=device, generator=g)
            xh, v = gen_chunk(G, ctx, n, g, device, x_noisy=(1 - SIG_P) * xi + SIG_P * eps)
            dens.append(((v - (eps - xi)) ** 2).mean())
            chunks.append(xh.detach())
            ctx = torch.cat(chunks, 1)
        den = torch.stack(dens).mean()
        mask[:k * C] = 0
        if arm == "hr":
            rho[:, :k * C] = 1
        else:
            chunks, ctx = [], None
    for i in range(len(chunks), K):
        xt, _ = gen_chunk(G, ctx, n, g, device)
        chunks.append(xt)
        ctx = torch.cat([c.detach() for c in chunks], 1)
    return torch.cat(chunks, 1), rho, mask, den


def dmd_loss(y, rho, mask, teacher, critic, g):
    n = y.shape[0]
    sig = 0.02 + 0.96 * torch.rand(n, 1, device=y.device, generator=g)
    eps = torch.randn(y.shape, device=y.device, generator=g)
    m4 = mask[None, :, None, None]
    with torch.no_grad():
        s4 = sig[:, :, None, None]
        ys = (1 - s4) * y + s4 * eps
        mu_t, mu_c = teacher.mu(ys, sig), critic.mu(ys, sig, rho)
        norm = ((y - mu_t).abs() * m4).sum((1, 2, 3), keepdim=True) / (mask.sum() * H * H)
        grad = (mu_c - mu_t) / norm.clamp_min(1e-3) * m4
    return 0.5 * ((y - (y - grad).detach()) ** 2).mean((1, 2, 3)).mean()


def critic_loss(y, rho, mask, critic, g):
    n = y.shape[0]
    sig = 0.02 + 0.96 * torch.rand(n, 1, device=y.device, generator=g)
    eps = torch.randn(y.shape, device=y.device, generator=g)
    s4 = sig[:, :, None, None]
    v = critic((1 - s4) * y + s4 * eps, sig.expand(-1, FR), rho)
    return (((v - (eps - y)) ** 2).mean((2, 3)) * mask).sum(1).mean() / mask.sum()


def draw_k(arm, g, device):
    if arm not in ("hr", "ctl") or torch.rand(1, generator=g, device=device).item() < 0.5:
        return 0
    return K_CHOICES[int(torch.randint(0, len(K_CHOICES), (1,), generator=g, device=device))]


def grad_norm(loss, params):
    gs = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return math.sqrt(sum((x ** 2).sum().item() for x in gs if x is not None))


def train_student(G, digits, teacher, arm, seed, device, iters, bs, lr_g, lr_c, lam_scale, log):
    """One generator update and two critic updates (on the same detached samples) per iteration."""
    g = torch.Generator(device=device).manual_seed(4000 + seed)
    torch.manual_seed(4000 + seed)
    critic = Net().to(device); critic.load_state_dict(teacher.state_dict())
    ema = Net().to(device); ema.load_state_dict(G.state_dict())
    og = torch.optim.AdamW(G.parameters(), lr_g, betas=(0.0, 0.999), weight_decay=0.0)
    oc = torch.optim.AdamW(critic.parameters(), lr_c, betas=(0.0, 0.999), weight_decay=0.0)
    for _ in range(100):                                    # critic warm-up on self-rollouts
        with torch.no_grad():
            y, rho, mask, _ = build_sample(G, digits, "sf", 0, bs, g, device)
        lc = critic_loss(y, rho, mask, critic, g)
        oc.zero_grad(set_to_none=True); lc.backward(); oc.step()
    lam, ratios = 0.0, []
    if arm in ("hr", "ctl"):                                # weight: gradient norm 0.5 x that of DMD
        params = list(G.parameters())
        for k in K_CHOICES * 2:
            _, _, _, den = build_sample(G, digits, "hr", k, bs, g, device)
            y, rho, _, _ = build_sample(G, digits, "sf", 0, bs, g, device)
            mask = torch.ones(FR, device=device); mask[:k * C] = 0
            ratios.append(grad_norm(den, params) / max(grad_norm(dmd_loss(y, rho, mask, teacher, critic, g), params), 1e-12))
        ratios.sort()
        lam = lam_scale * 0.5 / (0.5 * (ratios[2] + ratios[3]))
    t0 = time.time()
    for it in range(iters):
        k = draw_k(arm, g, device)
        y, rho, mask, den = build_sample(G, digits, arm, k, bs, g, device)
        ld = dmd_loss(y, rho, mask, teacher, critic, g)
        loss = ld + (lam * den if den is not None else 0.0)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at iteration {it}")
        og.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 10.0); og.step()
        ema_update(ema, G, 0.99)
        yd = y.detach()
        for _ in range(2):
            lc = critic_loss(yd, rho, mask, critic, g)
            oc.zero_grad(set_to_none=True); lc.backward(); oc.step()
        if it % 100 == 99:
            log.append({"it": it + 1, "dmd": ld.item(), "critic": lc.item(), "den": None if den is None else den.item()})
            print(f"{arm} it {it + 1} dmd {ld.item():.4f} critic {lc.item():.4f} {time.time() - t0:.0f}s", flush=True)
    return ema, lam, ratios


# ---------------------------------------------------------------- evaluation
class Feat(nn.Module):
    """Small CNN on single frames: which digits are present (multi-label). Its features are used for a Frechet distance."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(128, 64), nn.ReLU())
        self.head = nn.Linear(64, 10)

    def forward(self, x):                                   # x (n,H,H)
        f = self.body(x[:, None])
        return f, self.head(f)


def train_feat(digits, labels, device, steps=3000, bs=256):
    g = torch.Generator(device=device).manual_seed(123)
    torch.manual_seed(123)
    net = Feat().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(steps):
        x, idx = sample_clips(digits, bs, 1, g, device, return_idx=True)
        tgt = torch.zeros(bs, 10, device=device).scatter_(1, labels[idx], 1.0)
        loss = Fn.binary_cross_entropy_with_logits(net(x[:, 0])[1], tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval().requires_grad_(False)


def frechet(a, b):
    a, b = a.double(), b.double()
    ma, mb, Sa, Sb = a.mean(0), b.mean(0), torch.cov(a.T), torch.cov(b.T)
    ev = torch.linalg.eigvals(Sa @ Sb).real.clamp_min(0).sqrt().sum()
    return ((ma - mb) ** 2).sum().item() + (torch.trace(Sa) + torch.trace(Sb) - 2 * ev).item()


@torch.no_grad()
def rollout(G, n, frames, g, device):
    ctx, ch = None, []
    for _ in range(math.ceil(frames / C)):
        x0, _ = gen_chunk(G, ctx, n, g, device)
        ch.append(x0)
        ctx = torch.cat(ch[-(CTX // C):], 1)
    return torch.cat(ch, 1)[:, :frames]


@torch.no_grad()
def evaluate(G, digits, feat, seed, device, n=2000, frames=64, bs=250):
    g = torch.Generator(device=device).manual_seed(9000 + seed)
    fake = torch.cat([rollout(G, bs, frames, g, device) for _ in range(n // bs)])
    real = sample_clips(digits, n, frames, g, device)
    ref = sample_clips(digits, n, frames, g, device)
    def feats(x):
        return torch.cat([feat(x[i:i + 2000])[0] for i in range(0, x.shape[0], 2000)])
    out = {"fd": {}, "fd_floor": {}}
    for name, (a, b) in {"1_16": (0, 16), "17_32": (16, 32), "49_64": (48, 64)}.items():
        fr = feats(real[:, a:b].reshape(-1, H, H))
        out["fd"][name] = frechet(feats(fake[:, a:b].reshape(-1, H, H)), fr)
        out["fd_floor"][name] = frechet(feats(ref[:, a:b].reshape(-1, H, H)), fr)
    def stats(x):
        ink = (x > 0).float().mean((0, 2, 3))
        sharp = ((x[..., 1:, :] - x[..., :-1, :]).abs().mean((0, 2, 3)) + (x[..., :, 1:] - x[..., :, :-1]).abs().mean((0, 2, 3)))
        return {"ink": ink.tolist(), "sharp": sharp.tolist(), "std": x.std((0, 2, 3)).tolist()}
    out["fake"], out["real"] = stats(fake), stats(real)
    return out, fake[:8]


# ---------------------------------------------------------------- utilities
def save_png(path, clips, scale=2):
    """clips (n, f, H, H) in [-1,1] -> a grey PNG grid, one clip per row. No external dependency."""
    x = ((clips.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
    n, f = x.shape[:2]
    pad = 1
    grid = torch.full((n * (H + pad) + pad, f * (H + pad) + pad), 60, dtype=torch.uint8)
    for i in range(n):
        for j in range(f):
            grid[pad + i * (H + pad): pad + i * (H + pad) + H, pad + j * (H + pad): pad + j * (H + pad) + H] = x[i, j]
    grid = grid.repeat_interleave(scale, 0).repeat_interleave(scale, 1)
    h, w = grid.shape
    raw = b"".join(b"\x00" + grid[r].numpy().tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", choices=["teacher", "data", "init", "train"], required=True)
    ap.add_argument("--arm", choices=["sf", "hr", "ctl", "init"], default="sf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)       # teacher / init steps
    ap.add_argument("--iters", type=int, default=2000)        # generator updates
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr_g", type=float, default=2e-5)
    ap.add_argument("--lr_c", type=float, default=1e-4)
    ap.add_argument("--lam_scale", type=float, default=1.0)
    ap.add_argument("--teacher", default=None)                # path to teacher weights
    ap.add_argument("--init", default=None)                   # path to the student initial weights
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)          # teacher learning rate
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    global AMP, DIM, DEPTH
    AMP, DIM, DEPTH = a.amp, a.dim, a.depth
    dev = a.device
    os.makedirs(a.out, exist_ok=True)
    digits, labels = load_mnist(a.data, dev)
    g = torch.Generator(device=dev).manual_seed(7000 + a.seed)
    t0 = time.time()
    if a.cmd == "data":
        save_png(os.path.join(a.out, "real.png"), sample_clips(digits, 8, FR, g, dev))
        return
    if a.cmd == "teacher":
        log = []
        net = train_teacher(digits, a.seed, dev, a.steps, a.bs, log, a.lr)
        torch.save(net.state_dict(), os.path.join(a.out, f"teacher_s{a.seed}.pt"))
        fake = sample_teacher(net, 8, g, dev)
        save_png(os.path.join(a.out, f"teacher_s{a.seed}_samples.png"), fake)
        save_png(os.path.join(a.out, "real.png"), sample_clips(digits, 8, FR, g, dev))
        json.dump({"seed": a.seed, "steps": a.steps, "bs": a.bs, "log": log, "seconds": time.time() - t0,
                   "sample_mean": fake.mean().item(), "sample_std": fake.std().item()},
                  open(os.path.join(a.out, f"teacher_s{a.seed}.json"), "w"))
        return
    teacher = Net().to(dev); teacher.load_state_dict(torch.load(a.teacher, map_location=dev))
    teacher.eval().requires_grad_(False)
    fpath = os.path.join(a.out, "feat.pt")
    if os.path.exists(fpath):
        feat = Feat().to(dev); feat.load_state_dict(torch.load(fpath, map_location=dev)); feat.eval().requires_grad_(False)
    else:
        feat = train_feat(digits, labels, dev); torch.save(feat.state_dict(), fpath)
    if a.cmd == "init":
        G = pretrain_student(digits, teacher, a.seed, dev, a.steps, a.bs)
        torch.save(G.state_dict(), os.path.join(a.out, f"init_s{a.seed}.pt"))
        res, tag = {"arm": "init", "seed": a.seed, "args": vars(a)}, f"init_s{a.seed}"
    else:
        G = Net().to(dev); G.load_state_dict(torch.load(a.init, map_location=dev))
        log = []
        G, lam, ratios = train_student(G, digits, teacher, a.arm, a.seed, dev, a.iters, a.bs, a.lr_g, a.lr_c, a.lam_scale, log)
        tag = f"{a.arm}{'' if a.lam_scale == 1.0 else '-lam' + str(a.lam_scale)}_s{a.seed}"
        res = {"arm": a.arm, "seed": a.seed, "args": vars(a), "lambda": lam, "lambda_ratios": ratios, "log": log}
        torch.save(G.state_dict(), os.path.join(a.out, tag + ".pt"))      # EMA weights, for mm_eval.py
    res["eval"], strip = evaluate(G, digits, feat, a.seed, dev, n=a.eval_n)
    res["seconds"] = time.time() - t0
    save_png(os.path.join(a.out, tag + "_rollout.png"), strip[:, ::2])
    json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"))
    print(tag, "FD", {k: round(v, 3) for k, v in res["eval"]["fd"].items()},
          "floor", {k: round(v, 3) for k, v in res["eval"]["fd_floor"].items()}, f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
