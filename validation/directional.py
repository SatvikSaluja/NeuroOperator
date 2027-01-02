import torch as t
from torch import nn
from torch.nn import functional as F
import math

t.set_num_threads(1)


def block(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


class Fourier(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        self.weight = nn.Parameter(t.randn(w, w, 16, dtype=t.cfloat) / w**0.5)
        self.local = nn.Linear(w, w)

    def forward(self, x):
        z = t.fft.rfft(x, dim=1)
        u = t.zeros_like(z)
        u[:, :16] = t.einsum("bki,iok->bko", z[:, :16], self.weight)
        return F.gelu(self.local(x) + t.fft.irfft(u, n=x.size(1), dim=1))


class Net(nn.Module):
    def __init__(self, name, D):
        super().__init__()
        self.k = name
        self.op = name not in ("point", "A11", "spectral")
        if self.op:
            self.kernels = nn.ModuleList([block(6, 16, 9) for _ in range(2)])
        if name == "A11":
            self.branches = nn.ModuleList([block(9, 16, 8) for _ in range(2)])
        if name == "spectral":
            self.spec = nn.Sequential(
                nn.Linear(D, 16), Fourier(), Fourier(), block(16, 32, 2)
            )
            return
        w = 88 if name == "point" else 80
        self.read = nn.Sequential(
            nn.Linear(D + (0 if name == "point" else 16), w),
            nn.SiLU(),
            nn.Linear(w, w),
            nn.SiLU(),
            nn.Linear(w, 48),
            nn.SiLU(),
            nn.Linear(48, 2),
        )
        if name in ("A7", "A8", "A10", "expert"):
            self.fast = block(48, 16, 2)
        if name == "A5":
            self.radius = nn.Linear(3, 1)

    def forward(self, x):
        k = self.k
        if k == "spectral":
            n = len(x)
            xx = F.pad(x, (0, 0, 0, (-n) % 128))
            return self.spec(xx.reshape(-1, 128, x.size(1))).reshape(-1, 2)[:n]
        if k in ("A3", "A13", "A15", "A4", "A5"):
            x = x.clone()
            if k == "A3":
                x[:, 45:59] = 0
                x[:, 62:] = 0
            if k == "A13":
                x[:, 38:45] = 0
                x[:, 69:71] = 0
            if k == "A15":
                x[:, 31:45] = 0
        v = x[:, :6]
        lag = x[:, 6:12]
        mass = x[:, 12:18]
        delta = v - x[:, 18:19]
        if self.op:
            token = t.stack(
                [
                    v,
                    lag,
                    lag.abs(),
                    delta,
                    t.asinh(delta * 30),
                    t.tanh(6 * v - 9) if k != "A13" else v * 0,
                ],
                2,
            )
            z = t.cat(
                [f(token[:, i * 3 : i * 3 + 3]) for i, f in enumerate(self.kernels)], 1
            )
            a = z[:, :, 0]
            val = z[:, :, 1:]
            if k not in ("A14", "A12"):
                a = a + mass.clamp_min(1e-15).log()
            if k == "A5":
                a = a - lag.abs() * F.softplus(self.radius(x[:, 19:22]))
            if k in (
                "A6",
                "A7",
                "A8",
                "A9",
                "A10",
                "A13",
                "A14",
                "A15",
                "pooled",
                "unnorm",
                "expert",
            ):
                a = a + t.log(0.5 * t.exp(-lag.abs()) + 0.5 * t.exp(-0.25 * lag.abs()))
            if k == "A10":
                val = val * (1 + t.tanh(x[:, 31:39])[:, None, :])
            if k == "A12":
                a = a - (delta.square() + lag.square())
            a = a.masked_fill(mass == 0, -1e8)
            if k in ("pooled", "A12"):
                w = a.softmax(1).reshape(-1, 2, 3)
            elif k == "unnorm":
                w = (a.clamp(-40, 6).exp()).reshape(-1, 2, 3)
            else:
                w = a.reshape(-1, 2, 3).softmax(2)
            z = (w[:, :, :, None] * val.reshape(-1, 2, 3, 8)).sum(2).flatten(1)
            x = t.cat([x, z], 1)
        elif k == "A11":
            x = t.cat(
                [x]
                + [
                    f(t.cat([u[:, 3 * i : 3 * i + 3] for u in (v, lag, mass)], 1))
                    for i, f in enumerate(self.branches)
                ],
                1,
            )
        h = self.read[:-1](x)
        z = self.read[-1](h)
        if hasattr(self, "fast"):
            gate = t.sigmoid(3 * (x[:, 2:4].max(1).values - 1.35) + x[:, 20] - 1)
            z = z + gate[:, None] * self.fast(h)
        if k == "A8":
            z = t.stack([z[:, 0], z[:, 1] + 0.2 * x[:, 59]], 1)
        if k == "A9":
            # conditional slope prior on size of correction, in residual units
            limit = (x[:, 21] * 800 + 0.1 + x[:, 22] * 3) / x[:, 59].exp()
            z = t.stack([limit * t.tanh(z[:, 0] / limit), z[:, 1]], 1)
        return z


def law(model, x, b, s):
    z = model(x)
    shape = x[:, 60].clamp(0, 1)
    noise = x[:, 22]
    # inverse variance blending of noisy anchors and residual, fixed 1 mV reference
    gate = shape + noise.square() / (noise.square() + 1) * (1 - shape)
    return b + gate * s * z[:, 0], 0.005 + s * (0.005 + F.softplus(z[:, 1]))


def crps(e, s):
    return e * t.erf(e / s / math.sqrt(2)) + s * (
        math.sqrt(2 / math.pi) * t.exp(-0.5 * (e / s) ** 2) - 1 / math.sqrt(math.pi)
    )
