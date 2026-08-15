"""Residual corrections with tied update equations, optionally reset each ms."""

import copy
import resource
import time
from pathlib import Path

import numpy as np
import torch
from design import traces
from fit import seeds
from multifidelity import Correction
from torch import nn

root = Path("phase4")
scale = np.load("phase3/results/multifidelity.npz")["scale"]


def read(tag, n=32, key="y"):
    return np.stack([np.load(root / f"data/{tag}_{i}.npz")[key] for i in range(n)])


def tensor(z):
    return torch.tensor(z / scale, dtype=torch.float32)


class State(nn.Module):
    def __init__(self, c, mode):
        super().__init__()
        self.local = nn.Conv1d(c, 16, 5, padding=2)
        self.cell = nn.GRU(16, 16, batch_first=True)
        self.head = nn.Sequential(
            nn.Conv1d(16, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, c, 1)
        )
        self.mode = mode

    def forward(self, z):
        x = torch.nn.functional.gelu(self.local(z)).transpose(1, 2)
        h = self.cell(x if self.mode == "memory" else x.reshape(-1, 1, 16))[
            0
        ].reshape_as(x)
        return self.head((h + x).transpose(1, 2))


def model(c, mode):
    return Correction(c) if mode == "fourier" else State(c, mode)


def train(tag, mode):
    start = time.perf_counter()
    get = lambda k, n: tensor(
        traces("low" + k, n) if tag == "low" else read("fast" + k, n)
    )
    x = get("fit", 256)
    v = get("val", 40)
    y = tensor(traces("fit", 256))
    a = tensor(traces("val", 40))
    for seed in seeds:
        for c in [2, 1]:
            path = root / f"{tag}-{mode}-{seed}-{c}.pt"
            if path.exists():
                continue
            torch.manual_seed(seed)
            m = model(c, mode)
            opt = torch.optim.AdamW(m.parameters(), lr=0.003)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500, eta_min=0.0001)
            best = np.inf
            hist = []
            t = time.perf_counter()
            for step in range(1, 501):
                if step % 8 == 1:
                    batches = iter(torch.randperm(256).split(32))
                i = next(batches)
                z = x[i, :c]
                loss = (z + m(z) - y[i, :c]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                sch.step()
                if step % 20 == 0:
                    with torch.no_grad():
                        pred = v[:, :c] + m(v[:, :c])
                        if c == 1:
                            score = float((a[:, :c] - pred).square().mean())
                        else:
                            ref = (a.numpy() * scale).sum(1)
                            score = float(
                                np.mean(
                                    np.linalg.norm(
                                        (pred.numpy() * scale).sum(1) - ref, axis=1
                                    )
                                    / np.linalg.norm(ref, axis=1)
                                )
                            )
                        hist.append((step, float(loss), score))
                        if score < best:
                            best = score
                            state = copy.deepcopy(m.state_dict())
            torch.save(
                {
                    "state": state,
                    "history": hist,
                    "seconds": time.perf_counter() - t,
                    "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "params": sum(p.numel() for p in m.parameters()),
                },
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
            print(path, best, time.perf_counter() - start, flush=True)


def predictor(tag, mode):
    nets = {1: [], 2: []}
    for seed in seeds:
        for c, members in nets.items():
            m = model(c, mode)
            m.load_state_dict(
                torch.load(root / f"{tag}-{mode}-{seed}-{c}.pt", weights_only=True)[
                    "state"
                ]
            )
            members.append(m.eval())

    @torch.no_grad()
    def predict(z):
        x = tensor(z)
        q = x.clone()
        for c in [2, 1]:
            q[:, :c] = x[:, :c] + sum(m(x[:, :c]) for m in nets[c]) / 3
        return q.numpy() * scale

    return predict


if __name__ == "__main__":
    for tag, mode in [
        ("low", "memory"),
        ("low", "reset"),
        ("fast", "fourier"),
        ("fast", "memory"),
    ]:
        train(tag, mode)
