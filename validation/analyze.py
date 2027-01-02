"""Aggregate local posterior batches. Only grouped results are exported."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from posterior import ARMS, GAINS, DRIVES, NOISE, valid, draws
from metrics import metrics, summarize
from scipy.stats import binomtest

from settings import RESULTS as out

folder = Path(sys.argv[1])
target, drive = draws()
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
paired = []
bootstrap = np.random.default_rng(20270102)
maps = []
for n, sigma in enumerate(NOISE):
    for k, model in enumerate(ARMS):
        lp = logs[n, :, k]
        frame = metrics(lp, target)
        if model == "A10":
            neural = frame
        if model == "sparse":
            for group in [-1, 0, 1, 2]:
                mask = drive == group if group >= 0 else np.ones(len(drive), bool)
                fields = ["mae", "median_mae", "mse", "median_mse", "coverage"]
                delta = (
                    neural[fields].to_numpy(float)[mask]
                    - frame[fields].to_numpy(float)[mask]
                )
                # Resample whole matched profiles, sharing the resampled IDs across metrics.
                draws_of_means = []
                for _ in range(100):
                    idx = bootstrap.integers(len(delta), size=(100, len(delta)))
                    draws_of_means.append(
                        np.column_stack([v[idx].mean(1) for v in delta.T])
                    )
                bounds = np.quantile(np.vstack(draws_of_means), [0.025, 0.975], axis=0)
                for field, x, ci in zip(fields, delta.T, bounds.T):
                    paired.append(
                        dict(
                            sigma=sigma,
                            drive="all" if group < 0 else DRIVES[group],
                            metric=field,
                            n=len(x),
                            mean_delta=x.mean(),
                            low=ci[0],
                            high=ci[1],
                            paired_median=np.median(x),
                            below_minus_05=int((x < -0.05).sum())
                            if field == "mae"
                            else None,
                            above_plus_05=int((x > 0.05).sum())
                            if field == "mae"
                            else None,
                        )
                    )
        for d in [-1, 0, 1, 2]:
            f = frame if d == -1 else frame[drive == d]
            rows.append(
                dict(
                    sigma=sigma,
                    model=model,
                    drive="all" if d == -1 else DRIVES[d],
                    **summarize(f),
                )
            )
        if sigma == 3 and model in ["sparse", "A10"]:
            for (a, b), group in frame.groupby([drive, target]):
                interval = binomtest(
                    int(group.coverage.sum()), len(group)
                ).proportion_ci(method="wilson")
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
                        coverage_low=interval.low,
                        coverage_high=interval.high,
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
pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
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
