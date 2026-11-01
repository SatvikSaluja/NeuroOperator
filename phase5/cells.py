"""Cell-specific correction from the costed coarse dipoles, soma voltages and events."""

import csv
from functools import lru_cache

import numpy as np
import torch
from common import path
from learn import Local, loss_fn
from scipy.signal import lfilter
from torch import nn

from models import Fourier


@lru_cache(maxsize=1)
def incoming():
    # Flatten all incoming contacts onto pyramidal cells. Columns are indexed by source.
    edges = []
    with open("phase3/edges.csv") as f:
        for row in csv.DictReader(f):
            i = int(row["source"])
            j = int(row["target"])
            if j % 12 < 3:
                continue
            r = ["ampa", "nmda", "gabaa", "gabab"].index(row["receptor"])
            a = int(i >= 24 and i < 48)
            b = int(12 <= i < 15 and j >= 15 and r == 2)
            v = [
                i,
                j // 12 * 9 + j % 12 - 3,
                r,
                float(row["realized_weight"]),
                float(row["realized_delay"]),
                a,
                b,
            ]
            edges.append(v)
            if a:
                edges.append([i + 45, *v[1:]])
    return np.array(edges).T


def conductance(gids, times, n, gains, variant, clock=40):
    # Propagate continuous AMPA/NMDA/GABA-A/B kernels after numerical delivery.
    # Only source events of this paid coarse solve are used. The hybrid control changes
    # the rounding of external arrivals, whose continuous times are known a priori.
    source, dst, r, w, delay, exc, inh = incoming()
    gain = w * (1 + (gains[0] - 1) * exc + (gains[1] - 1) * inh)
    if variant == "gabab":
        gain = gain * (1 + 0.15 * (r == 3))
    if variant == "nmda":
        gain = gain * (1 + 0.15 * (r == 1))
    seq = np.full((93, 1 + np.bincount(gids, minlength=93).max()), 100.0)
    seen = np.zeros(93, "i")
    for g, t in zip(gids, times):
        seq[g, seen[g]] = t
        seen[g] += 1
    a = seq[source.astype(int)] + delay[:, None]
    rows, spikes = np.nonzero(a < 80.0)
    a = a[rows, spikes]
    rec = r[rows].astype(int)
    target = dst[rows].astype(int)
    phase = np.floor(n * a + 0.5) / n
    sample = np.ceil(phase).astype(int)
    tau1 = np.array([0.5, 1.0, 0.5, 1.0])
    tau2 = np.array([5.0, 20.0, 5.0, 20.0])

    def trace(tau):
        buf = np.zeros((18, 4, 81))
        np.add.at(
            buf, (target, rec, sample), gain[rows] * np.exp((phase - sample) / tau[rec])
        )
        for j, t in enumerate(tau):
            buf[:, j] = lfilter([1.0], [1.0, -np.exp(-1 / t)], buf[:, j], axis=-1)
        return buf[:, :, :80]

    u = trace(tau2) - trace(tau1)
    ext = source[rows] >= 24
    dx = np.where(ext, phase - np.floor(clock * a + 0.5) / clock, 0.0)
    quant = np.zeros((18, 2, 81))
    np.add.at(quant, (target, rec % 2, sample), dx * gain[rows])
    return np.concatenate([u, quant[:, :, :80]], 1).reshape(2, 9, 6, 80)


def features(z, n, variant="base", clock=40):
    assert int(z["n"]) == n

    def blocks(a):
        return a.reshape(2, 9, 80, -1).transpose(0, 1, 3, 2)

    dip = blocks(z["cell"])
    v = blocks(z["volt"].reshape(2, 12, -1)[:, 3:])
    gids, times = z["gids"], z["times"]
    if z["p"][5]:
        # HNN allocates prox1 before dist in a two-pulse run. Use the canonical
        # [prox0,dist,prox1] order from the pre-integration event record.
        events = z["events"]
        ix = np.flatnonzero(events >= 0)
        times = np.r_[times[gids < 24], events[ix]]
        gids = np.r_[gids[gids < 24], ix + 24]
    extra = conductance(gids, times, n, z["p"], variant, clock)
    return np.concatenate([dip, v, extra], axis=2).astype("f")


def load_cells(split, count, n, variant="base", start=0):
    if split not in ["train", "val", "random"]:
        raise ValueError(split)
    x = []
    y = []
    g = []
    for i in range(start, start + count):
        with (
            np.load(path(split, i, n, variant)) as z,
            np.load(path(split, i, 40, variant)) as f,
        ):
            np.testing.assert_array_equal(z["p"], f["p"])
            x.append(features(z, n, variant))
            y.append(f["cell"][:, :, ::5])
            g.append((z["p"][:2] - 1) / 0.4)
    return tuple(torch.from_numpy(np.array(t, "f")) for t in (x, g, y))


class Cells(nn.Module):
    def __init__(self, n, width=16, depth=3, mode="full", spectral=False):
        super().__init__()
        self.samples = n // (n // 5 if n % 5 == 0 else n // 4)
        s = self.samples
        self.mode = mode
        self.register_buffer("mean", torch.zeros(1, 2, 1, 2 * s + 6, 1))
        self.register_buffer("sd", torch.ones_like(self.mean))
        self.register_buffer("scale", torch.ones(1, 2, 1))
        self.register_buffer("local_scale", torch.ones(1, 2, 1, 1))
        self.register_buffer(
            "radius",
            torch.tensor([2, 1, 2, 1, 0, 1, 2, 1, 2]).view(1, 1, 9, 1, 1).float(),
        )
        self.lift = nn.Conv1d(2 * s + 10, width, 1)
        self.layers = nn.Sequential(
            *[Local(width, 2**j, 3, 0.0, nn.GELU) for j in range(depth)]
        )
        if spectral:
            self.layers.append(Fourier(width, 8))
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(width, 1, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def normalize(self, x, y):
        sd, mean = torch.std_mean(x, dim=(0, 2, 4), keepdim=True)
        self.sd.copy_(sd.clamp_min(1.0e-9))
        self.mean.copy_(mean)
        self.local_scale.copy_(y.square().mean((0, 2, 3), keepdim=True).sqrt())
        self.scale.copy_(y.sum(2).square().mean((0, 2), keepdim=True).sqrt())

    def encode(self, x, g):
        b = len(x)
        s = self.samples
        v = (x - self.mean) / self.sd
        # All variants use identical parameter counts. A mask only changes availability.
        if self.mode == "dip":
            v[:, :, :, s:] = 0.0
        if self.mode == "volt":
            v[:, :, :, 2 * s :] = 0.0
        if self.mode == "receptor":
            v[:, :, :, 2 * s + 4 :] = 0.0
        layer = torch.arange(2, device=x.device).view(1, 2, 1, 1, 1).float()
        extra = [
            self.radius - 1.0,
            layer,
            g[:, 0].view(-1, 1, 1, 1, 1),
            g[:, 1].view(-1, 1, 1, 1, 1) * layer,
        ]
        h = torch.cat([v] + [a.expand(b, 2, 9, 1, 80) for a in extra], 3)
        return self.layers(self.lift(h.reshape(b * 18, -1, 80)))

    def forward(self, x, g):
        b = len(x)
        z = self.encode(x, g)
        q = self.out(z).view(b, 2, 9, 80)
        return x[:, :, :, 0] + q * self.local_scale

    def objective(self, x, g, y, weight, kind="relative"):
        q = self(x, g)
        return (
            loss_fn(self, q.sum(2), y.sum(2), kind)
            + weight * ((q - y) / self.local_scale).square().mean()
        )
