"""Aggregate local posterior batches. Only grouped results are exported."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from posterior import ARMS, GAINS, DRIVES, LEVELS, NOISE, valid

from settings import RESULTS as out

folder = Path(sys.argv[1])
rng = np.random.default_rng(9104703)
target = rng.integers(49, size=10000)
drive = rng.integers(3, size=10000)
parts = []
for j in range(0, 10000, 32):
    path = folder / f"{j}.npz"
    ids = np.arange(j, min(j + 32, 10000))
    if j == 0:
        with np.load(path) as raw:
            key = str(raw["identity"])
    if not valid(path, ids, key):
        raise ValueError(f"Check {path}")
    with np.load(path) as raw:
        parts.append(raw["logp"])
logs = np.concatenate(parts, axis=1)
rows = []
maps = []
for n, sigma in enumerate(NOISE):
    for k, model in enumerate(ARMS):
        lp = logs[n, :, k]
        w = np.exp(lp)
        mean = w @ GAINS
        grid = w.reshape(-1, 7, 7)
        median = np.stack(
            [LEVELS[(grid.sum(axis=a).cumsum(1) >= 0.5).argmax(1)] for a in (1, 2)],
            axis=1,
        )
        diff = mean - GAINS[target]
        alt = median - GAINS[target]
        order = np.sort(w)[:, ::-1]
        ix = np.arange(len(w))
        selected = w >= order[ix, (order.cumsum(1) >= 0.9).argmax(1), None]
        frame = pd.DataFrame(
            dict(
                mae=abs(diff).mean(1),
                mse=(diff**2).mean(1),
                median_mae=abs(alt).mean(1),
                median_mse=(alt**2).mean(1),
                coverage=selected[ix, target],
                content=(w * selected).sum(1),
                nll=-lp[ix, target],
            )
        )
        for d in [-1, 0, 1, 2]:
            f = frame if d == -1 else frame[drive == d]
            vals = f.mae
            rows.append(
                dict(
                    sigma=sigma,
                    model=model,
                    drive="all" if d == -1 else DRIVES[d],
                    n=len(f),
                    **f.mean().to_dict(),
                    p50=vals.median(),
                    p90=vals.quantile(0.90),
                    p95=vals.quantile(0.95),
                    p99=vals.quantile(0.99),
                    worst1=vals.nlargest(int(np.ceil(0.01 * len(f)))).mean(),
                    worst5=vals.nlargest(int(np.ceil(0.05 * len(f)))).mean(),
                    above_025=(vals > 0.025 + 1e-8).mean(),
                    above_050=(vals > 0.05 + 1e-8).mean(),
                )
            )
        if sigma == 3 and model in ["sparse", "A10"]:
            for (a, b), group in frame.groupby([drive, target]):
                maps.append(
                    dict(
                        model=model,
                        drive=DRIVES[a],
                        sodium=GAINS[b, 0],
                        potassium=GAINS[b, 1],
                        n=len(group),
                        mae=group.mae.mean(),
                        coverage=group.coverage.mean(),
                        coverage_se=group.coverage.sem(),
                        mae_se=group.mae.sem(),
                    )
                )
table = pd.DataFrame(rows)
overall = table[table.drive == "all"].set_index(["sigma", "model"])
old = pd.read_csv(out / "reference.csv").set_index(["sigma", "model"])
for col in ["mae", "nll", "coverage", "content"]:
    np.testing.assert_allclose(
        overall.loc[old.index, col], old[col], atol=1e-7, rtol=1e-6
    )
table.to_csv(out / "posterior.csv", index=False)
maps = pd.DataFrame(maps)
maps.to_csv(out / "grid.csv", index=False)
fig, axes = plt.subplots(
    2, 3, figsize=(12, 7.7), layout="constrained", sharex=True, sharey=True
)
for group, row in zip(["sparse", "A10"], axes):
    for amp, ax in zip(DRIVES, row):
        sub = maps[(maps.model == group) & (maps.drive == amp)]
        values = sub.pivot(index="potassium", columns="sodium", values="coverage")
        img = ax.imshow(
            100 * (1 - values), origin="lower", cmap="magma", vmin=0, vmax=100
        )
        ax.set_title(f"{group} · drive {amp}")
        ax.set_xticks([0, 2, 4, 6], ["0.85", "0.95", "1.05", "1.15"])
        ax.set_yticks([0, 2, 4, 6], ["0.85", "0.95", "1.05", "1.15"])
        for (y, x), value in np.ndenumerate(values.to_numpy()):
            ax.text(
                x,
                y,
                f"{100 * (1 - value):.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.4 else "black",
            )
fig.supxlabel("Sodium gain")
fig.supylabel("Potassium gain")
fig.suptitle("True gain pair excluded from reported set (%) · 3 mV noise")
fig.colorbar(img, ax=axes, label="Miss rate (%)")
fig.savefig(out / "grid.png", dpi=150)
print(overall.loc[3, ["mae", "median_mae", "coverage", "p99"]])
