from systems import *
import torch as t
from torch import nn
from torch.nn import functional as F

t.set_num_threads(1)
w = 24
models = ["fno", "secant", "deeponet", "tcn", "gru", "ode"]


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(t.randn(w, w, 12, 2) * 0.1)
        self.skip = nn.Linear(w, w)

    def forward(self, x):
        z = t.fft.rfft(x, dim=1)[:, :12]
        z = t.einsum("bki,ijk->bkj", z, t.view_as_complex(self.a))
        return F.gelu(self.skip(x) + t.fft.irfft(z, n=x.shape[1], dim=1))


class Model(nn.Module):
    def __init__(self, d, name):
        super().__init__()
        self.name = name
        self.enc = nn.Linear(d + 2, w)
        self.out = nn.Linear(w, 1)
        if name == "gru":
            self.op = nn.GRU(w, w, batch_first=True)
        if name == "ode":
            self.op = nn.Linear(w, w)
        if name in ("fno", "secant"):
            self.op = nn.Sequential(*[Fourier() for _ in range(3)])
        if name == "tcn":
            self.op = nn.ModuleList(
                [nn.Conv1d(w, w, 3, dilation=2**i) for i in range(6)]
            )
        if name == "deeponet":
            self.enc = nn.Sequential(nn.Linear(128 + d, w), nn.GELU(), nn.Linear(w, w))
            self.op = nn.Sequential(
                nn.Linear(1, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh()
            )
            del self.out

    def forward(self, p, x, dt=0.5):
        B, L = x.shape
        g = t.arange(L, dtype=x.dtype)[:, None] * (dt / 64)
        p = (p - 0.5) * 4
        if self.name == "deeponet":
            u = F.interpolate(x[:, None], 128, mode="linear", align_corners=False)[:, 0]
            return self.enc(t.cat([p, u], 1)) @ self.op(g).T
        z = self.enc(
            t.cat(
                [p[:, None].expand(-1, L, -1), x[:, :, None], g.expand(B, -1, -1)], -1
            )
        )
        if self.name == "gru":
            z = self.op(z)[0]
        elif self.name == "ode":
            s = t.zeros_like(z[:, 0])
            r = []
            for u in z.unbind(1):
                s = s + dt * ((self.op(s) + u).tanh() - s)
                r.append(s)
            z = t.stack(r, 1)
        elif self.name == "tcn":
            z = z.transpose(1, 2)
            for op in self.op:
                z = z + F.gelu(op(F.pad(z, (2 * op.dilation[0], 0))))
            z = z.transpose(1, 2)
        else:
            z = self.op(z)
        return self.out(z).squeeze(-1)


def tensor(x):
    return t.as_tensor(x, dtype=t.float32)


def fit(system, name, seed):
    guard()
    file = C / f"{system}-{name}-{seed}.pt"
    t.manual_seed(seed)
    d = dims[system]
    m = Model(d, name)
    if file.exists():
        z = t.load(file, weights_only=True)
        m.load_state_dict(z["model"])
        return m.eval(), z
    start = time.monotonic()
    p, e, idx = train(d)
    p = tensor(np.stack([p, p + e, p - e], 1))
    x = tensor(protocol()[idx])
    y = tensor(np.load(C / f"{system}-train.npz")["y"])
    mu = y.mean()
    sd = y.std()
    y = (y - mu) / sd
    denom = (y[:, 1] - y[:, 2]).square().mean().clamp_min(1e-12)
    opt = t.optim.Adam(m.parameters(), lr=0.003)
    sch = t.optim.lr_scheduler.CosineAnnealingLR(opt, 600)
    hist = []
    for j in range(600):
        if j % 50 == 0:
            guard()
        b = t.randint(512, (32,))
        v = (
            m(p[b].flatten(0, 1), x[b].repeat_interleave(3, 0)).reshape(32, 3, -1)
            - y[b]
        )
        loss = v.square().mean()
        if name == "secant":
            loss = loss + 0.25 * (v[:, 1] - v[:, 2]).square().mean() / denom
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        hist.append(loss.item())
    z = dict(
        model=m.state_dict(),
        mu=mu,
        sd=sd,
        history=hist,
        seconds=time.monotonic() - start,
        params=sum(v.numel() for v in m.parameters()),
    )
    t.save(z, file.with_suffix(".tmp"))
    file.with_suffix(".tmp").replace(file)
    print(file, round(z["seconds"], 2), hist[-1], flush=True)
    return m.eval(), z


if __name__ == "__main__":
    system = sys.argv[1]
    generate(system)
    for seed in seeds:
        for name in models:
            fit(system, name, seed)
