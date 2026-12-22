"""Summarize test-time interventions with schedule bootstrap intervals."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d = Path(__file__).parent / "rings-v1"
with (d / "ring_case.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, protocol in zip(axs, ["standard", "stress"]):
    for k, color, label in [
        ("ignore", "#a34828", "Edges ignored"),
        ("online", "#27548b", "Predicted events"),
        ("oracle", "#14745e", "Reference events*"),
        ("single", "#50505e", "Isolated cells"),
    ]:
        vals = np.array(
            [
                [
                    float(r[k])
                    for r in rows
                    if r["protocol"] == protocol and r["size"] == str(n)
                ]
                for n in (2, 4, 8)
            ]
        )
        sample = np.random.default_rng(6719).integers(64, size=(4000, 64))
        lo, hi = np.quantile(vals[:, sample].mean(-1), [0.025, 0.975], axis=1)
        ax.fill_between(range(3), lo, hi, color=color, alpha=0.09)
        ax.plot(
            vals.mean(1),
            "o--" if k in ("oracle", "single") else "o-",
            color=color,
            label=label,
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["2", "4", "8"],
        xlabel="Cells in directed ring",
        title="Standard coupling"
        if protocol == "standard"
        else "Stronger coupling and longer delay",
        ylim=(0, 23),
    )
axs[0].set_ylabel("Mean voltage RMSE (mV)")
axs[1].legend(ncol=2, fontsize=8, loc="lower center", frameon=False)
fig.supxlabel(
    "* Reference events require the numerical solution. Shading shows 95% schedule bootstrap intervals.",
    fontsize=9,
)
fig.savefig(d / "feedback.png", dpi=190)
