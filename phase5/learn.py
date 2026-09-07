"""Coarse-only inputs. Labels are the separate 40 steps/ms layer records."""

import numpy as np
import torch
import torch.nn.functional as F
from common import path
from torch import nn

from models import Fourier


def batch_input(z, n, rep):
    # z is exclusively the paid coarse integration. Never read a fine record here.
    assert int(z["n"]) == n and n < 40

    def patches(a):
        return (
            a.reshape(2, -1, 80, a.shape[-1] // 80)
            .transpose(0, 1, 3, 2)
            .reshape(2, -1, 80)
        )

    if rep == "grid":
        return z["y"].astype("f")[:, None, :]
    dense = patches(z["native"])
    if rep == "dense":
        return dense
    cell = z["cell"]
    volt = z["volt"].reshape(2, 12, -1)
    if rep == "moment":
        return np.concatenate(
            [
                dense,
                patches(cell.std(1)),
                patches(volt.mean(1)),
                patches(volt.std(1)),
                patches(volt.max(1)),
            ],
            axis=1,
        )
    if rep == "cell":
        return np.concatenate([dense, patches(cell), patches(volt)], axis=1)
    raise ValueError(rep)


def load_data(split, count, n, rep, variant="base"):
    if split not in ("train", "random", "val"):
        raise ValueError("held-out records forbidden during development")
    x = y = g = None
    for i in range(count):
        with (
            np.load(path(split, i, n, variant)) as z,
            np.load(path(split, i, 40, variant)) as fine,
        ):
            f = batch_input(z, n, rep)
            if i == 0:
                x = np.empty((count, *f.shape), dtype="f")
                y = np.empty((count, 2, 80), dtype="f")
                g = np.empty((count, 2), dtype="f")
            x[i] = f
            p = z["p"]
            assert np.array_equal(p, fine["p"]) and int(fine["n"]) == 40
            g[i] = (p[:2] - 1) / 0.4
            y[i] = fine["y"]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return tuple(map(torch.from_numpy, (x, g, y)))


class Local(nn.Module):
    def __init__(self, w, d, k, drop, act):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(w, w, k, padding=(k // 2) * d, dilation=d),
            act(),
            nn.Dropout(drop),
            nn.Conv1d(w, w, 1),
        )

    def forward(self, x):
        return x + self.body(x)


class Multi(nn.Module):
    def __init__(self, w, act):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(w, w, 5, stride=2, padding=2),
            act(),
            nn.Conv1d(w, w, 5, padding=2),
            act(),
            nn.Conv1d(w, w, 1),
        )

    def forward(self, x):
        return x + F.interpolate(
            self.trunk(x), size=x.shape[-1], mode="linear", align_corners=False
        )


class Attention(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True)

    def forward(self, x):
        t = self.norm(x.transpose(1, 2))
        return x + self.attn(t, t, t, need_weights=False)[0].transpose(1, 2)


class Patch(nn.Module):
    """Upper output is independent of any L5 input, including the inhibitory gain."""

    def __init__(self, cfg, channels):
        super().__init__()
        w = cfg["width"]
        k = cfg["kernel"]
        act = {"gelu": nn.GELU, "silu": nn.SiLU}[cfg["act"]]
        self.cfg = cfg
        self.register_buffer("center", torch.zeros(1, 2, channels, 1))
        self.register_buffer("spread", torch.ones_like(self.center))
        self.register_buffer("scale", torch.ones(1, 2, 1))
        self.register_buffer("mask", torch.tensor([[1.0, 0.0], [1.0, 1.0]]))
        self.lift = nn.Conv1d(channels * 2 + 4, w, 1)
        layers = []
        for j in range(cfg["depth"]):
            layers.append(
                Local(
                    w,
                    ([1, 2, 4, 1][j % 4] if cfg["dilate"] else 1),
                    k,
                    cfg["drop"],
                    act,
                )
            )
            if j == 0:
                if cfg["arch"] == "spectral":
                    layers.extend([Fourier(w, cfg["modes"]), act()])
                elif cfg["arch"] == "multi":
                    layers.append(Multi(w, act))
                elif cfg["arch"] == "attention":
                    layers.append(Attention(w))
        self.body = nn.Sequential(*layers)
        self.stencil = cfg["arch"] == "stencil"
        self.head = nn.Sequential(
            act(), nn.Conv1d(w, 1 + (cfg["n"] if self.stencil else 0), 1)
        )
        if cfg["init"] == "zero":
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def normalize(self, x, y):
        # Fixed training-only scales saved in model state.
        std, mean = torch.std_mean(x, dim=(0, 3), keepdim=True)
        if self.cfg["norm"] == "rms":
            self.spread.copy_((std.square() + mean.square()).sqrt().clamp_min(1e-8))
        else:
            self.center.copy_(mean)
            self.spread.copy_(std.clamp_min(1e-8))
        self.scale.copy_(y.square().mean((0, 2), keepdim=True).sqrt().clamp_min(1e-9))

    def forward(self, x, g):
        b = len(x)
        inputs = (x - self.center) / self.spread
        h = (inputs[:, None] * self.mask[None, :, :, None, None]).reshape(b * 2, -1, 80)
        controls = g[:, None] * self.mask[None]
        flags = torch.eye(2, device=x.device).expand(b, -1, -1)
        cond = torch.cat([controls, flags], -1).reshape(2 * b, 4, 1).expand(-1, -1, 80)
        h = self.body(self.lift(torch.cat([h, cond], 1)))
        u = self.head(h).view(b, 2, -1, 80)
        q = u[:, :, 0] * self.scale
        if self.stencil:
            # A learned convex combination of paid, within-ms numerical samples.
            q = q + (u[:, :, 1:].softmax(dim=2) * x[:, :, : self.cfg["n"]]).sum(2)
        else:
            q = q + x[:, :, 0]
        return q


def loss_fn(model, pred, y, kind):
    r = (pred - y) / model.scale
    mse = r.square().mean()
    if kind == "mse":
        return mse
    rel = lambda err, ref: (
        err.square().sum(-1) / (ref.square().sum(-1) + 1.0e-12)
    ).mean()
    v = rel(pred - y, y)
    agg = rel((pred - y).sum(1), y.sum(1))
    base = 0.25 * mse + 0.35 * v + 0.4 * agg
    if kind == "derivative":
        base = base + 0.1 * torch.diff(r).square().mean()
    if kind == "spectrum":

        def spectrum(z):
            return torch.fft.rfft(z / model.scale, norm="ortho").abs()

        base = base + 0.2 * (spectrum(pred) - spectrum(y)).square().mean()
    if kind == "peak":
        base = (
            base
            + 0.1
            * ((pred.abs().amax(-1) - y.abs().amax(-1)) / model.scale.squeeze(-1))
            .square()
            .mean()
        )
    return base
