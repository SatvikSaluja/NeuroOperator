"""Retrospective acquisition policy trial. The screening function has no fine-label path.

Compare new sets of 256 each. The committee is fit only on the first 256
training pairs. A random subset is kept in both active arms to avoid
collapsing training support onto the tail. The decision is written before
loading any of the added labels.
"""

import json
import time
import numpy as np
import torch
from cells import features
from cell_search import train
from common import LOG, atomic, lock, log, path
from contrast import net, read
from hybrid import record, guard
from precision import candidate
from refine import collect

N = 256
seeds = [11, 29, 67]
mode = "deliver3"


def fitting(arm, seed, batch, val, stop):
    cfg = candidate(
        20,
        len(batch[0]),
        1600,
        "policy" + arm,
        seed,
        lr=0.002,
        residual=0.15,
        numerical=mode,
    )
    train(cfg, stop, provider=lambda n, c: (batch, val))
    return cfg["name"]


def read_candidates():
    x = []
    g = []
    for i in range(2048):
        with np.load(record("random", i, 20, mode)) as z:
            x.append(features(z, 20))
            g.append((z["p"][:2] - 1) / 0.4)
    return torch.tensor(np.asarray(x, "f")), torch.tensor(np.asarray(g, "f"))


def covariates(x, g):
    d = x[:, :, :, 0].numpy()
    v = x[:, :, :, 5].numpy()
    z = [g.numpy(), d.max((2, 3)), d.min((2, 3)), np.abs(d.sum(2)).max(-1)]
    for lo, hi in [(10, 40), (40, 80)]:
        r = np.diff(d[..., lo:hi], axis=-1)
        u = v[..., lo:hi]
        z.extend(
            [
                np.abs(r).mean((2, 3)),
                np.abs(r).max((2, 3)),
                r.sum(2).std(-1),
                (u > 0).mean((2, 3)),
                np.abs(u + 65).mean((2, 3)),
            ]
        )
    return np.column_stack(z)


@torch.no_grad()
def select(base, x, g, committee):
    dest = LOG / "acquisition.json"
    if dest.exists():
        return json.loads(dest.read_text())

    def preds(x, g):
        return np.stack(
            [
                torch.cat(
                    [
                        m(x[j : j + 32], g[j : j + 32]).sum((1, 2))
                        for j in range(0, len(g), 32)
                    ]
                ).numpy()
                for m in committee
            ]
        )

    forecasts = preds(x, g)
    disagreement = np.linalg.norm(forecasts.std(0), axis=-1) / np.linalg.norm(
        forecasts.mean(0), axis=-1
    )
    u, h, y = base
    d = y.sum((1, 2)).numpy()
    delta = np.linalg.norm(preds(u, h).mean(0) - d, axis=-1) / np.linalg.norm(
        d, axis=-1
    )
    z = covariates(u, h).astype(float)
    new = covariates(x, g)
    mu = z.mean(0)
    sd = z.std(0).clip(1.0e-9)
    Z = (z - mu) / sd
    w = np.linalg.solve(Z.T @ Z + 20 * np.eye(Z.shape[1]), Z.T @ np.log(delta + 1.0e-6))
    score = ((new - mu) / sd) @ w
    rnd = np.random.default_rng(95037).permutation(len(x))

    def top(a):
        indices = rnd[N // 2 :]
        return np.r_[rnd[: N // 2], indices[np.argsort(a[indices])[-N // 2 :]]].tolist()

    decision = dict(
        random=rnd[:N].tolist(),
        disagreement=top(disagreement),
        predicted_error=top(score),
    )
    assert all(len(set(ids)) == N for ids in decision.values())
    np.savez_compressed(
        LOG / "screen_scores.npz", disagreement=disagreement, predicted=score
    )
    atomic(dest, decision)
    log("acquisition_screen", cases=len(x), base=N)
    return decision


def main():
    stop = time.monotonic() + 2600
    base = collect(20, mode, "train", N, "cell")
    val = collect(20, mode, "val", 128, "cell")
    committee = [net(read(fitting("base", s, base, val, stop))) for s in seeds]
    while not record("random", 2047, 20, mode).is_file():
        time.sleep(10)
        guard(stop)
    start = time.monotonic()
    x, g = read_candidates()
    selection = select(base, x, g, committee)
    print("feature and screen seconds", round(time.monotonic() - start, 2), flush=True)
    for arm in ["sobol", *selection]:
        if arm == "sobol":
            add = collect(20, mode, "train", N, "cell", start=N)
        else:
            ids = selection[arm]
            y = []
            for i in ids:
                with np.load(path("random", i, 40)) as f:
                    y.append(f["cell"][:, :, ::5])
            add = x[ids], g[ids], torch.from_numpy(np.array(y, "f"))
        batch = tuple(torch.cat(pair) for pair in zip(base, add))
        for seed in seeds:
            fitting(arm, seed, batch, val, stop)


if __name__ == "__main__":
    with lock("policy"):
        main()
