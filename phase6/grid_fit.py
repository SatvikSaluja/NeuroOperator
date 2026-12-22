"""Shared temporal residual correction. Test loader runs only after all fits."""

import sys
import time

import numpy as np
import torch
from grid import file, params, root
from torch import nn

torch.set_num_threads(1)
models = root / "models"
models.mkdir(exist_ok=True)
arms = ["blind", "clock", "scaled"]
seeds = [11, 29, 67]
epochs = 80


def collect(ids, grids):
    rows = []
    for i in ids:
        for n in grids:
            with np.load(file(i, n, "ref")) as u, np.load(file(i, n, "fast")) as v:
                for z in u, v:
                    np.testing.assert_array_equal(z["p"], params[i])
                rows.append(
                    dict(
                        i=i,
                        n=n,
                        p=params[i, :4],
                        y=u["y"],
                        q=v["q"],
                        f=v["f"],
                        sim=u["seconds"],
                        qcost=v["q_s"],
                        fcost=v["f_s"],
                        mismatch=u["spikes"] != v["q_count"],
                    )
                )
    return {k: np.stack([a[k] for a in rows]) for k in rows[0]}


def encode(d, arm):
    q = d["q"] / np.array([0.0005, 0.0025])[None, :, None]
    g = (d["p"] - [1, 1, 26, 52]) / [0.4, 0.4, 4, 5]
    n = d["n"]
    clock = np.log2(n / 40) if arm == "clock" else np.zeros(len(n))
    x = np.concatenate(
        [
            q,
            np.diff(q, axis=2, prepend=q[:, :, :1]),
            np.repeat(np.c_[g, clock][:, :, None], 80, axis=2),
        ],
        1,
    )
    scale = (40 / n) ** 2 if arm == "scaled" else np.ones(len(n))
    return torch.tensor(x, dtype=torch.float32), torch.tensor(
        scale[:, None, None] * np.array([2e-5, 1e-4])[None, :, None],
        dtype=torch.float32,
    )


def build():
    return nn.Sequential(
        nn.Conv1d(9, 32, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(32, 32, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(32, 32, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(32, 2, 1),
    )


def key(a, s):
    return models / f"{a}-{s}.pt"


def relative(x, y):
    return np.linalg.norm((x - y).sum(1), axis=-1) / np.linalg.norm(y.sum(1), axis=-1)


def fit(d, v, a, s):
    path = key(a, s)
    if path.exists():
        return
    torch.manual_seed(s)
    start = time.perf_counter()
    m = build()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    x, b = encode(d, a)
    vx, vb = encode(v, a)
    target = torch.tensor(d["y"] - d["q"], dtype=torch.float32)
    norm = torch.tensor(np.linalg.norm(d["y"].sum(1), axis=1), dtype=torch.float32)
    history = []
    best = np.inf
    for ep in range(epochs):
        if (root.parent / "STOP").exists():
            raise SystemExit(1)
        for j in torch.randperm(len(x)).split(24):
            opt.zero_grad()
            err = m(x[j]) * b[j] - target[j]
            loss = (
                (err.sum(1).square().sum(1) + 0.25 * err.square().sum((1, 2)))
                / norm[j].square()
            ).mean() * 1000
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        with torch.no_grad():
            pred = v["q"] + (m(vx) * vb).numpy()
            r = relative(pred, v["y"]).reshape(-1, 2).mean(0)
            history.append(r.tolist())
            if r.mean() < best:
                best = r.mean()
                state = {k: w.clone() for k, w in m.state_dict().items()}
                hit = ep + 1
    t = path.with_suffix(".tmp")
    torch.save(
        dict(
            state=state, history=history, epoch=hit, seconds=time.perf_counter() - start
        ),
        t,
    )
    t.replace(path)
    print(a, s, hit, history[hit - 1], flush=True)


def train():
    d = collect(range(96), [40, 160])
    v = collect(range(96, 120), [40, 160])
    for s in seeds:
        for a in arms:
            fit(d, v, a, s)


if __name__ == "__main__" and sys.argv[1] == "train":
    train()
