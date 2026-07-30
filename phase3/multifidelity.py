"""The only simulated input is the explicitly costed coarse-step dipole."""

import copy
import time

import numpy as np
import torch
from assess import out, stats, table
from design import base, traces
from fit import seeds
from torch import nn

from evaluate import ci
from models import Fourier


class Correction(nn.Module):
    def __init__(self, c=2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c, 16, 5, padding=2),
            nn.GELU(),
            Fourier(16, 12),
            nn.GELU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, c, 1),
        )

    def forward(self, x):
        return self.body(x)


def main():
    data = {}
    for k, n in [("fit", 256), ("val", 40), ("new", 64)]:
        y = traces(k, n)
        z = traces("low" + k, n)
        if k == "fit":
            scale = np.sqrt((y * y).mean((0, 2), keepdims=True))
        data[k] = [torch.tensor(q / scale, dtype=torch.float32) for q in [z, y]]
    results = []
    z, y = data["fit"]
    v, a = data["val"]
    x, _b = data["new"]
    target = traces("new")
    raw = {"coarse": x.numpy() * scale}
    shrink = (z * y).sum((0, 2)) / z.square().sum((0, 2))
    raw["scalar"] = (x * shrink[None, :, None]).numpy() * scale
    for mode in ["direct", "residual", "upper"]:
        if mode == "upper":
            z, y, v, a, x = [t[:, :1] for t in (z, y, v, a, x)]
        models = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = Correction(z.shape[1])
            path = base / f"ck/mf{mode}{seed}.pt"
            if not path.exists():
                t = time.perf_counter()
                opt = torch.optim.AdamW(m.parameters(), lr=0.003)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, 500, eta_min=0.0001
                )
                best = np.inf
                hist = []
                for step in range(1, 501):
                    if step % 8 == 1:
                        batches = iter(torch.randperm(len(y)).split(32))
                    i = next(batches)
                    opt.zero_grad()
                    pred = m(z[i]) + (z[i] if mode != "direct" else 0)
                    loss = (pred - y[i]).square().mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        m.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    sched.step()
                    if step % 20 == 0:
                        with torch.no_grad():
                            q = (m(v) + (v if mode != "direct" else 0)).numpy() * scale
                        score = (
                            float(((m(v) + v - a).square().mean()).detach())
                            if mode == "upper"
                            else stats(a.numpy() * scale, q)["rel"]
                        )
                        hist.append([step, loss.item(), float(score)])
                        if score < best:
                            best = float(score)
                            state = copy.deepcopy(m.state_dict())
                            at = step
                torch.save(
                    {
                        "state": state,
                        "history": hist,
                        "seed": seed,
                        "best": best,
                        "step": at,
                        "seconds": time.perf_counter() - t,
                    },
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)
            f = torch.load(path, weights_only=True)
            m.load_state_dict(f["state"])
            models.append(m.eval())
            print(mode, seed, f["best"], f["step"], f["seconds"], flush=True)
        with torch.no_grad():
            raw[mode] = (
                sum(m(x) for m in models) / 3 + (x if mode != "direct" else 0)
            ).numpy() * scale
            ts = []
            for i in range(55):
                t = time.perf_counter()
                sum(m(x[:1]) for m in models) / 3 + x[:1]
                ts.append(time.perf_counter() - t)
            print(mode, "correction ms", np.median(ts[5:]) * 1000)
    raw["constrained"] = raw["residual"].copy()
    raw["constrained"][:, :1] = raw.pop("upper")[:, :1]

    def loss(q):
        return np.linalg.norm((q - target).sum(1), axis=1) / np.linalg.norm(
            target.sum(1), axis=1
        )

    for k, q in raw.items():
        change = loss(q) - loss(raw["coarse"])
        l, h = ci(change)
        results.append(
            dict(model=k, **stats(target, q), delta=change.mean(), lower=l, upper=h)
        )
    print("residual vs direct CI", ci(loss(raw["residual"]) - loss(raw["direct"])))
    table("multifidelity.csv", results)
    np.savez_compressed(out / "multifidelity.npz", truth=target, scale=scale, **raw)


if __name__ == "__main__":
    main()
