"""Serial warm paired timings, excluding disk and model initialization."""

import resource
import sys
import time
from pathlib import Path

import numpy as np

root = Path("phase4")
if "solver" in sys.argv:
    from circuit import h, network

    p = np.loadtxt(root / "test.csv", delimiter=",")
    samples = np.zeros((13, 3))
    for i, row in enumerate(p[:13]):
        for j in np.roll(np.arange(3), i % 3):
            d = [0.025, 0.05, 0.0625][j]
            start = time.perf_counter()
            dip = h.simulate_dipole(
                network(*row), tstop=80.0, dt=d, n_trials=1, verbose=False
            )[0]
            y = np.stack([dip.data[k][:: round(1 / d)][:80] for k in ["L2", "L5"]])
            samples[i, j] = time.perf_counter() - start
            tag = ["fine", "low", "fast"][j]
            np.testing.assert_array_equal(y, np.load(root / f"data/{tag}_{i}.npz")["y"])
    np.savetxt(root / "times.csv", samples, delimiter=",")
    print(
        "verified 39 traces",
        np.median(samples[1:], axis=0),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
else:
    import torch
    from analysis4 import methods, predictor, read, save
    from controls import features
    from design import traces
    from scipy.linalg import solve

    raw = list((root / "data").glob("*.npz"))
    print(
        "runs seconds rss",
        len(raw),
        sum(float(np.load(f)["seconds"]) for f in raw),
        max(int(np.load(f)["rss"]) for f in raw),
    )
    files = list(root.glob("*.pt")) + list((root / "ck").glob("*.pt"))
    fits = [torch.load(f, weights_only=True) for f in files]
    print(
        "fits seconds rss",
        len(fits),
        sum(m.get("info", m)["seconds"] for m in fits),
        max(m.get("info", m)["rss"] for m in fits),
    )
    x, y = traces("lowfit", 256), traces("fit", 256)
    start = time.perf_counter()
    for j in range(2):
        xx = features(x[:, j], 4).reshape(-1, 9)
        g = xx.T @ xx
        solve(
            g + np.eye(9) * 1e-6 * np.trace(g), xx.T @ y[:, j].ravel(), assume_a="pos"
        )
    lin = time.perf_counter() - start
    times = np.loadtxt(root / "times.csv", delimiter=",")[1:]
    t = np.median(times, axis=0)
    rows = []
    for name, func in dict(
        **methods(),
        fast=lambda z: z,
        fastF=predictor("fast", "fourier"),
        fastM=predictor("fast", "memory"),
    ).items():
        fast = name.startswith("fast")
        tag = "fast" if fast else "low"
        x = read(tag)
        dt = []
        for i in range(26):
            start = time.perf_counter()
            func(x[i : i + 1])
            dt.append(time.perf_counter() - start)
        over = np.median(dt[2:])
        runtime = t[2 if fast else 1] + over
        if name == "constrained":
            paths = [
                f for f in Path("phase3/ck").glob("mf*.pt") if "direct" not in f.name
            ]
        else:
            paths = list(
                root.glob(
                    tag
                    + "-"
                    + {"fastM": "memory", "fastF": "fourier"}.get(name, name)
                    + "-*.pt"
                )
            )
        fit = sum(torch.load(f, weights_only=True)["seconds"] for f in paths) + (
            lin if name == "linear" else 0
        )
        pairs = 0 if not fit else 256 if name == "linear" else 296
        cost = fit + pairs * (t[0] + t[2 if fast else 1])
        rows.append(
            {
                "name": name,
                "ms": 1000 * runtime,
                "overhead": 1000 * over,
                "speed": t[0] / runtime,
                "fit": fit,
                "cold": cost,
                "breakeven": np.ceil(cost / (t[0] - runtime)),
            }
        )
    save("cost", rows)
    print("ML process rss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
