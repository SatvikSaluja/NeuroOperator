"""Exploratory paired analysis of the archived 64-schedule clock experiment."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
store = root / "phase5/store"
out = root / "phase6"
labels = ["Q2", "D20net", "D20netScaled", "F20Scaled"]
with open(root / "phase5/results/clock_transfer.csv") as f:
    old = {
        (int(r["reference"]), r["model"]): float(r["mean"]) for r in csv.DictReader(f)
    }
grids = [40, 80, 160, 320]
rows = []
casewise = []
boot = np.random.default_rng(6612).integers(0, 64, (10000, 64))
for n in grids:
    ref, pred = [], {k: [] for k in labels}
    for j in range(0, 64, 4):
        with np.load(store / f"evaluation_v1/transfer/{j:03}-{n}.npz") as z:
            for k in labels:
                pred[k].extend(z[k].sum(1))
            for i in range(j, j + 4):
                with np.load(store / f"reference_v1/{i:03}-{n}.npz") as q:
                    np.testing.assert_array_equal(q["p"], z["p"][i - j])
                    ref.append(q["y"].sum(0))

    def norm(x):
        return np.linalg.norm(x, axis=1)

    y = np.array(ref)
    e = {k: norm(np.array(a) - y) / norm(y) for k, a in pred.items()}
    for k in labels:
        np.testing.assert_allclose(e[k].mean(), old[n, k], rtol=1e-9)
    for i in range(64):
        casewise.append(dict(grid=n, case=i, **{k: v[i] for k, v in e.items()}))
    for k in ["D20net", "Q2", "F20Scaled"]:
        diff = e["D20netScaled"] - e[k]
        lo, hi = np.quantile(diff[boot].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                grid=n,
                control=k,
                scaled_mean=e["D20netScaled"].mean(),
                control_mean=e[k].mean(),
                difference=diff.mean(),
                low=lo,
                high=hi,
                wins=int((diff < 0).sum()),
                n=64,
            )
        )
        print(n, k, *(f"{x:.5g}" for x in (diff.mean(), lo, hi)), rows[-1]["wins"])
for name, data in [("paired", rows), ("casewise", casewise)]:
    with open(out / (name + ".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
for k, label, color in zip(
    labels,
    [
        "Uncorrected solver",
        "Frozen neural correction",
        "Step-scaled neural correction",
        "Scaled numerical correction",
    ],
    ["#64748b", "#ba4f2f", "#1168bc", "#00785f"],
):
    ax.plot(
        range(4),
        [100 * old[n, k] for n in grids],
        marker="o",
        lw=2.3,
        color=color,
        label=label,
    )
ax.set_yscale("log")
ax.set_xticks(range(4), grids)
ax.set_xlabel("Reference integration steps per ms", labelpad=10)
ax.set_ylabel("Mean relative dipole error (%)")
ax.set_yticks(
    [0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"]
)
ax.grid(axis="y", alpha=0.22)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower left", fontsize=9)
ax.set_title(
    "Does the correction transfer to a finer time grid?",
    loc="left",
    weight="bold",
    pad=14,
)
fig.savefig(out / "transfer.png", dpi=180)
