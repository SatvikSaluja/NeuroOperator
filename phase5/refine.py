"""Train calibrated-size residuals of the preselected numerical methods.

Use the same validation rows for numerical and neural selection. Only the paid
coarse fields enter feature maps. Keep the reference out of feature code.
"""

import json
import os
import time
from functools import lru_cache
import numpy as np
import torch
from cells import features
from cell_search import train
from common import LOG, MODELS, atomic, lock, log, path
from hybrid import record
from learn import batch_input
from precision import candidate
from search import fit, config, guard


def files(n, count):
    choice = json.loads((LOG / "grid_choice.json").read_text())
    mode = choice[str(n)]
    for s, k in [("train", count), ("val", 128)]:
        for i in range(k - 1, -1, -1):
            if not record(s, i, n, mode).exists() or not path(s, i, 40).exists():
                return False
    return mode


@lru_cache(maxsize=2)
def collect(n, mode, split, count, kind, variant="base", start=0):
    if split not in ("train", "val", "random"):
        raise ValueError(split)
    x = []
    y = []
    g = []
    for i in range(start, start + count):
        with (
            np.load(record(split, i, n, mode, variant)) as z,
            np.load(path(split, i, 40, variant)) as f,
        ):
            assert int(f["n"]) == 40 and int(z["n"]) == n and n < 40
            np.testing.assert_array_equal(f["p"], z["p"])
            if kind == "cell":
                x.append(features(z, n, variant))
                y.append(f["cell"][:, :, ::5])
            else:
                x.append(batch_input(z, n, "dense"))
                y.append(f["y"])
            g.append((z["p"][:2] - 1) / 0.4)
    return tuple(torch.from_numpy(np.array(v, "f")) for v in (x, g, y))


def linear_solution(batch, lag=1):
    """Standardized temporal ridge on within-ms samples, masked by causal graph."""
    x, g, y = [a.numpy().astype(float) for a in batch]

    def design(c):
        return (
            np.concatenate(
                [np.roll(x[:, : c + 1], j, axis=-1) for j in range(-lag, lag + 1)],
                axis=2,
            )
            .reshape(len(x), -1, 80)
            .transpose(0, 2, 1)
            .reshape(len(x) * 80, -1)
        )

    result = {"lag": lag}
    for c in range(2):
        z = design(c)
        mu = z.mean(0)
        sd = z.std(0).clip(1e-9)
        a = (z - mu) / sd
        r = (y[:, c] - x[:, c, 0]).ravel()
        w = (
            np.linalg.solve(
                a.T @ a + len(a) * 1e-5 * np.eye(a.shape[1]), a.T @ (r - r.mean())
            )
            / sd
        )
        result[f"w{c}"] = w
        result[f"b{c}"] = r.mean() - mu @ w
    return result


def linear_predict(solution, x):
    lag = int(solution["lag"])

    def correct(c):
        z = np.concatenate(
            [np.roll(x[:, : c + 1], j, axis=-1) for j in range(-lag, lag + 1)], axis=2
        )
        return (
            np.einsum("bkt,k->bt", z.reshape(len(x), -1, 80), solution[f"w{c}"])
            + solution[f"b{c}"]
        )

    return x[:, :, 0] + np.stack([correct(c) for c in range(2)], 1)


def patch(n, mode, count, steps, seed, stop, arm=16):
    name = f"adapt{arm}-{n}-{count}-{steps}-{seed}"
    dest = MODELS / (name + ".pt")
    c = config(arm, seed=seed, count=count, n=n, steps=steps)
    c.update(numerical=mode)
    c["cfg"].update(rep="dense", init="zero", lr=0.0015 if n > 10 else 0.003)
    if dest.exists():
        r = torch.load(dest, weights_only=True)
        assert r["config"] == c
        if r["step"] >= steps:
            return
    data = [
        collect(n, mode, s, k, "dense") for s, k in [("train", count), ("val", 128)]
    ]
    output = MODELS / f"ridge-{n}-{count}.npz"
    if not output.exists():
        sol = linear_solution(data[0])
        x, g, y = data[1]
        u = linear_predict(sol, x.numpy())
        error = np.mean(
            np.linalg.norm((u - y.numpy()).sum(1), axis=-1)
            / np.linalg.norm(y.numpy().sum(1), axis=-1)
        )
        with output.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **sol, n=n, mode=mode, count=count, rel=error)
        output.with_suffix(".tmp").replace(output)
        print(output.name, round(error, 6), flush=True)
        log("linear_fit", label=output.name, n=n, mode=mode, count=count, rel=error)
    info = fit(c, steps, dest, stop, datasets=data)
    print(
        name,
        info["beststep"],
        round(info["rel"], 6),
        round(info["seconds"], 2),
        flush=True,
    )
    log("refined_patch", label=name, **info)


def recipient(n, mode, count, steps, seed, stop):
    cfg = candidate(
        n,
        count,
        steps,
        "refined",
        seed,
        lr=0.002,
        residual=0.15 if n > 10 else 0.4,
        numerical=mode,
    )

    def provider(n, count):
        return collect(n, mode, "train", count, "cell"), collect(
            n, mode, "val", 128, "cell"
        )

    train(cfg, stop, provider)


def main():
    os.nice(8)
    stop = time.monotonic() + 4800
    queue = []
    for n in [20, 10, 30, 16]:
        for method in ["dense", "cell", "local"]:
            queue.append([method, n, 512, 960, 11])
    for n in [20, 10, 30, 16]:
        for method in ["dense", "cell"]:
            queue.append([method, n, 1024, 2400, 11])
    for n in [20, 10]:
        for seed in [11, 29, 67]:
            queue.append(["cell", n, 2048, 3200, seed])
    atomic(LOG / "refine_settings.json", queue)
    for j, (method, n, count, steps, seed) in enumerate(queue):
        guard(stop)
        while not (LOG / "grid_choice.json").exists() or not (mode := files(n, count)):
            time.sleep(12)
            guard(stop)
        atomic(
            LOG / "refine_state.json",
            dict(
                index=j,
                total=len(queue),
                method=method,
                n=n,
                count=count,
                steps=steps,
                seed=seed,
            ),
        )
        if method == "cell":
            recipient(n, mode, count, steps, seed, stop)
        else:
            patch(n, mode, count, steps, seed, stop, 16 if method == "dense" else 1)
    atomic(LOG / "refine_state.json", dict(completed=len(queue)))


if __name__ == "__main__":
    with lock("neural"):
        main()
