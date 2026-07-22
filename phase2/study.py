"""Run from repository root with env.sh and PYTHONPATH including root."""

import copy
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from events import events
from torch import nn
from torch.nn import functional as F

from evaluate import metrics
from models import Fourier

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
root = Path("phase2")
out = root / "results"
ck = root / "checkpoints"
sizes = {
    "train": 256,
    "fixedtrain": 256,
    "val": 40,
    "fixedval": 40,
    "id": 48,
    "fixedid": 48,
    "det": 256,
    "grow": 768,
    "valid": 48,
    "Avalid": 48,
    "test": 64,
    "Atest": 64,
    "Acal": 64,
    "cal": 64,
    "late": 32,
    "double": 32,
    "high": 32,
    "grid0": 64,
    "grid1": 64,
    "off0": 32,
    "off1": 32,
}


def read(k, n=None):
    n = n or sizes[k]
    p, y = [], []
    for i in range(n):
        file = root / f"sim/{k}_{i}.npz"
        old = k in (
            "train",
            "fixedtrain",
            "val",
            "fixedval",
            "id",
            "fixedid",
            "grid0",
            "grid1",
            "off0",
            "off1",
        )
        if not old and not file.exists():
            raise FileNotFoundError(file)
        with np.load(file if not old else f"data/{k}_{i}.npz") as f:
            p.append(f["params" if old else "p"])
            y.append(f["y"][:, :320:2])
    return np.array(p), np.array(y)


def encode(p, kind, n=80, e=None):
    """External time impulses then Gaussian smoothing, no target dependence."""
    t = torch.arange(n) * 80 / n
    a, b, mu, d, _, double = torch.as_tensor(np.asarray(p), dtype=torch.float32).T[
        :, :, None
    ]
    g = lambda m, s: torch.exp(-0.5 * ((t - m) / s) ** 2)
    if kind == "nom":
        z = torch.stack([g(mu, 2.47) + double * g(mu + 8, 2.47), g(d, 3.85)], 1)
    else:
        if e is None:
            e = np.stack([events(v) for v in p])
        times = torch.as_tensor(e, dtype=torch.float32)[:, :, None]
        z = (
            g(times, 0.58)
            if kind != "bins"
            else ((times - t).abs() < 0.5 * 80 / n).float()
        )
        z = torch.cat([z[:, :24] + z[:, 45:], z[:, 24:45]], 1)
        if kind in ("radius", "arrival"):
            from events import groups as radial_groups
            from events import radii

            if kind == "arrival":
                factor = np.exp(-radii() / 9)
                delay = np.r_[np.full(12, 0.1), np.ones(12), np.full(21, 0.1)] / factor
                shift = torch.tensor(np.r_[delay, delay[:24]], dtype=torch.float32)[
                    None, :, None
                ]
                z = g(times + shift, 0.58)
                z = (
                    torch.cat([z[:, :24] + z[:, 45:], z[:, 24:45]], 1)
                    * torch.tensor(factor, dtype=torch.float32)[None, :, None]
                )
            z = torch.stack(
                [z[:, idx].sum(1) / len(idx) ** 0.5 for idx in radial_groups(kind)], 1
            )
        elif kind != "cell":
            groups = (24, 21) if kind == "pool" else (3, 9, 3, 9, 3, 9, 9)
            z = torch.stack(
                [v.sum(1) / v.shape[1] ** 0.5 for v in z.split(groups, 1)], 1
            )
    gains = torch.stack([(a - 1) / 0.4, (b - 1) / 0.4], 1).expand(-1, -1, n)
    return torch.cat([z, gains], 1)


class Net(nn.Module):
    def __init__(self, c, arch):
        super().__init__()
        self.arch = arch
        if arch == "compact":
            self.first = nn.Conv1d(c + 1, 20, 1)
            self.blocks = nn.ModuleList([Fourier(20, 16) for _ in range(3)])
            self.head = nn.Conv1d(20, 2, 1)
            return
        w = 24
        self.first = nn.Conv1d(c, w, 1)
        self.blocks = nn.ModuleList()
        for i, d in enumerate([1, 2, 4, 2, 1]):
            if arch == "fourier" or (arch == "hybrid" and i in [1, 3]):
                self.blocks.append(Fourier(w, 16))
            else:
                self.blocks.append(nn.Conv1d(w, w, 7, padding=3 * d, dilation=d))
        self.head = nn.Conv1d(w, 2, 1)

    def forward(self, x):
        if self.arch == "compact":
            t = torch.arange(x.size(-1)) * 2 / x.size(-1) - 1
            z = self.first(torch.cat([x, t.expand(len(x), 1, -1)], 1))
            for layer in self.blocks:
                z = F.gelu(layer(z))
            return self.head(z)
        z = self.first(x)
        for layer in self.blocks:
            z = z + F.gelu(layer(z))
        return self.head(z)


def objective(p, y, loss):
    base = F.mse_loss(p, y)
    if loss == "deriv":
        return base + 0.5 * F.mse_loss(p.diff(), y.diff())
    if loss == "multi":
        return (
            base
            + sum(F.mse_loss(F.avg_pool1d(p, k), F.avg_pool1d(y, k)) for k in (2, 4))
            * 0.25
        )
    if loss == "spectral":
        return base + 0.5 * F.mse_loss(
            torch.fft.rfft(p, norm="ortho").abs(), torch.fft.rfft(y, norm="ortho").abs()
        )
    return base


def arrays(task, count):
    a = task == "A"
    p, y = read("fixedtrain" if a else "train")
    if count > 256:
        m = 768 if task == "select" else count - 256
        x, z = read("det" if a else "grow", m)
        if task == "select":
            # Maximin acquisition in four normalized design coordinates only.
            from scipy.spatial.distance import cdist

            scale = np.array([0.8, 0.8, 8, 10])
            u = x[:, :4] / scale
            dist = cdist(u, p[:, :4] / scale).min(1)
            idx = []
            for _ in range(count - 256):
                j = dist.argmax()
                idx.append(j)
                dist = np.minimum(dist, cdist(u, u[j : j + 1])[:, 0])
            x, z = x[idx], z[idx]
        p, y = np.vstack([p, x]), np.vstack([y, z])
    return p[:count], y[:count]


def key(config, seed):
    return ck / f"{config}_{seed}.pt"


def fit(config, seed):
    task, kind, arch, count, loss, grid = config.split("-")
    count, n = int(count), int(grid)
    path = key(config, seed)
    if path.exists():
        return
    torch.manual_seed(seed)
    p, y = arrays(task, count)
    vp, vy = read("fixedval" if task == "A" else "val")
    x = encode(p, kind, n)
    vx = encode(vp, kind, n)
    scale = np.sqrt(np.mean(y[:, :, :: 160 // n] ** 2, axis=(0, 2), keepdims=True))
    if loss == "equal":
        scale[:] = np.sqrt(np.mean(scale**2))
    target = torch.tensor(y[:, :, :: 160 // n] / scale, dtype=torch.float32)
    net = Net(x.shape[1], arch)
    start = time.perf_counter()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    steps = 2400 if loss == "long" else (1200 if task == "A" else 800)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    history = []
    best = np.inf
    for step in range(1, steps + 1):
        if (step - 1) % (count // 32) == 0:
            batches = iter(torch.randperm(count).split(32))
        idx = next(batches)
        opt.zero_grad()
        pred = net(x[idx])
        obj = objective(pred, target[idx], loss)
        obj.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 40 == 0:
            with torch.no_grad():
                val = net(vx).numpy() * scale
            stats = metrics(val[:, :, :: n // 80], vy[:, :, ::2])
            score = stats["rel"].mean()
            history.append(
                [
                    step,
                    float(obj.detach()),
                    score,
                    stats["latency"].mean(),
                    stats["power"].mean(),
                ]
            )
            if score < best:
                state = copy.deepcopy(net.state_dict())
                best, at = score, step
    info = {
        "config": config,
        "seed": seed,
        "step": at,
        "val": float(best),
        "params": sum(p.numel() for p in net.parameters()),
        "seconds": time.perf_counter() - start,
        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(info), flush=True)
    torch.save(
        {
            "info": info,
            "history": np.array(history).tolist(),
            "state": state,
            "c": x.shape[1],
            "scale": torch.tensor(scale),
        },
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)


def restore(config, seed):
    f = torch.load(key(config, seed), weights_only=True)
    net = Net(f["c"], config.split("-")[2])
    net.load_state_dict(f["state"])
    return net.eval(), f["scale"].numpy()


@torch.no_grad()
def predict(config, p, seeds=(11,), e=None, n=None):
    x = encode(p, config.split("-")[1], n or int(config.split("-")[-1]), e)
    q = []
    for s in seeds:
        model, scale = restore(config, s)
        q.append(torch.cat([model(v) for v in x.split(64)]).numpy() * scale)
    return np.stack(q)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        for s in sys.argv[1].split(","):
            fit(name, int(s))
