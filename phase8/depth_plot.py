"""Render all four locked conditions and the three individual fits."""

import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

p = Path(__file__).parent
with (p / "depth_scores.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["drive"] == "all"]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
fig.subplots_adjust(left=0.06, right=0.98, top=0.73, bottom=0.22, wspace=0.34)
fig.text(
    0.025,
    0.91,
    "More training changed the value of more data",
    weight="bold",
    fontsize=17,
    color="#16273c",
)
fig.text(
    0.025,
    0.825,
    "128 held-out synthetic L5 profiles  •  Four drives per profile  •  Dots show individual training seeds",
    fontsize=11,
)
for ax, key, label, lim in zip(
    axes,
    ["mV", "relative", "F1"],
    ["RMSE (mV) ↓", "Centered relative error ↓", "Spike F1 (±1 ms) ↑"],
    [18, 1, 1.1],
):
    for n, offset, color in [(64, -0.18, "#50668a"), (512, 0.18, "#007b68")]:
        values = np.array(
            [
                [float(r[key]) for r in rows if r["arm"] == f"{n}-{step}"]
                for step in (200, 2400)
            ]
        )
        x = np.arange(2) + offset
        bars = ax.bar(
            x, values.mean(1), width=0.32, color=color, label=f"{n} training profiles"
        )
        for pos, v in zip(x, values):
            ax.text(
                pos, v.max() + 0.035 * lim, f"{v.mean():.2f}", ha="center", fontsize=10
            )
        ax.scatter(
            (x[:, None] + np.array([-0.06, 0, 0.06])).ravel(),
            values.ravel(),
            s=19,
            facecolor="white",
            edgecolor=color,
            zorder=4,
        )
    ax.set_xticks([0, 1], ["200 updates", "2,400 updates"])
    ax.set_title(label, fontsize=11)
    ax.set_ylim(0, lim)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
fig.savefig(p / "depth.png", dpi=175)
