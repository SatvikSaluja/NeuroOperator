import json
import time

import numpy as np
import torch
from assess import (
    base,
    batch,
    ci,
    configs,
    ensemble,
    out,
    patterns,
    predict,
    seeds,
    settings,
    table,
    traces,
)
from scipy.spatial.distance import cdist
from scipy.special import entr, softmax

from inverse import posterior


def quantile(post, grid, q):
    vals = []
    for j in range(2):
        idx = np.argsort(grid[:, j])
        vals.append(
            grid[idx, np.full(len(idx), j)][(post[..., idx].cumsum(-1) >= q).argmax(-1)]
        )
    return np.stack(vals, -1)


@torch.no_grad()
def main():
    p = settings("new")
    truth = p[:, :2]
    events = patterns("new")
    g = np.arange(8) * 0.1 + 0.65
    grid = np.array([[a, b] for a in g for b in g])
    params = np.repeat(p, 64, 0)
    params[:, :2] = np.tile(grid, (64, 1))
    signal = traces("new").sum(1)
    obs = signal[:, None, 20:76:4] + np.random.default_rng(5509).normal(
        0, 0.001, (64, 16, 14)
    )
    x = batch(p, events)
    fit = traces("fit").sum(1)[:, 20:76:4]
    theta = settings("fit")[:, :2]
    losses = {}
    rows = []
    raw = {"truth": truth, "grid": grid, "obs": obs}
    todo = []
    for name in ["prior", "kernel", "B", "C", "H", "node", "graph", "secant"]:
        t = time.perf_counter()
        support = grid
        if name == "prior":
            post = np.full((64, 16, 64), 1 / 64)
        elif name == "kernel":
            # Empirical simulator prior. Gaussian kernel on the same 14 samples.
            support = theta
            d = cdist(obs.reshape(-1, 14), fit, "sqeuclidean")
            post = softmax(-0.5 * d / 0.002**2, axis=1).reshape(64, 16, -1)
            raw["kernel_support"] = support
        else:
            if name in configs:
                bank = (
                    predict(configs[name], params, seeds, np.repeat(events, 64, axis=0))
                    .mean(0)
                    .sum(1)
                    .reshape(64, 64, 80)
                )
            else:
                model = ensemble(name)
                tg = torch.tensor(grid, dtype=torch.float32)
                bank = np.stack(
                    [
                        model(a[None].expand(64, -1, -1, -1), tg).sum(1).numpy()
                        for a in x
                    ]
                )
            post = np.stack(
                [posterior(z, q[:, 20:76:4], 0.001) for z, q in zip(obs, bank)]
            )
            raw["bank" + name] = bank
        est = post @ support
        elapsed = time.perf_counter() - t
        raw["p" + name] = post
        raw["est" + name] = est
        ae = abs(est - truth[:, None])
        loss = ae.mean((1, 2))
        losses[name] = loss
        lo, hi = ci(loss)
        left, right = quantile(post, support, 0.05), quantile(post, support, 0.95)
        hit = ((truth[:, None] >= left) & (truth[:, None] <= right)).mean((0, 1))
        rows.append(
            {
                "model": name,
                "mae": loss.mean(),
                "lo": lo,
                "hi": hi,
                "a": ae[:, :, 0].mean(),
                "b": ae[:, :, 1].mean(),
                "coverA": hit[0],
                "coverB": hit[1],
                "width": (right - left).mean(),
                "entropy": entr(post).sum(2).mean(),
                "sec": elapsed,
            }
        )
        if name in ("graph", "secant", "H", "B", "C"):
            for i in range(len(p)):
                todo.append(
                    ["replay" + name, i, est[i, 0].tolist() + p[i, 2:].tolist(), 0.025]
                )
        print(name, loss.mean(), flush=True)
    table("inverse.csv", rows)
    pairs = []
    for k in ["graph", "secant", "node", "H", "B", "C", "kernel"]:
        for j in ["prior", "B", "H", "kernel", "graph"]:
            d = losses[k] - losses[j]
            lo, hi = ci(d)
            pairs.append(
                {"model": k, "reference": j, "contrast": d.mean(), "lo": lo, "hi": hi}
            )
    table("inverse_pairs.csv", pairs)
    np.savez_compressed(out / "posterior.npz", **raw)
    (base / "replay.json").write_text(json.dumps(todo))


def check():
    f = np.load(out / "posterior.npz")
    truth = traces("new").sum(1)
    results = []
    for k in ["graph", "secant", "H", "B", "C"]:
        pred = traces("replay" + k).sum(1)
        loss = np.linalg.norm(pred - truth, axis=1) / np.linalg.norm(truth, axis=1)
        gain = abs(f["est" + k][:, 0] - f["truth"]).mean(1)
        lo, hi = ci(loss)
        results.append(
            {
                "name": k,
                "replay": loss.mean(),
                "lo": lo,
                "hi": hi,
                "mean_gain": gain.mean(),
                "low_wave_high_gain": int(((loss < 0.25) & (gain > 0.15)).sum()),
                "r": np.corrcoef(loss, gain)[0, 1],
            }
        )
    table("replays.csv", results)


if __name__ == "__main__":
    import sys

    if "check" in sys.argv:
        check()
    else:
        main()
