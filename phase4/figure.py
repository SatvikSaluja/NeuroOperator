"""One figure for the central intervention and speed trade-off."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path("phase4")


def rows(name):
    with (root / f"{name}.csv").open() as f:
        return {r["name"]: r for r in csv.DictReader(f)}


d = rows("forward")
c = rows("cost")
fig, (ax, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
colors = ["#728499", "#8a5798", "#cc6026", "#238585", "#173b56"]
labels = ["Graph", "Coarse", "Linear", "Phase III", "Recurrent"]
for j, k in enumerate(["graph", "coarse", "linear", "constrained", "memory"]):
    vals = [float(d[k][m]) for m in ("amplitude", "skill")]
    ax.barh(
        4 - j + 0.16,
        vals[0],
        0.29,
        color=colors[j],
        label="RMS ratio" if not j else None,
    )
    ax.barh(
        4 - j - 0.16,
        vals[1],
        0.29,
        color=colors[j],
        alpha=0.48,
        label="Change skill" if not j else None,
    )
    for offset, v in zip([0.16, -0.16], vals):
        ax.text(v + 0.015, 4 - j + offset, f"{v:.3f}", va="center", fontsize=8)
ax.set_yticks(np.arange(5), labels[::-1])
ax.set_xlim(0, 1.18)
ax.set_ylim(-0.5, 4.8)
ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
ax.set_title(
    "A   Response to recipient reassignment", loc="left", weight="bold", fontsize=12
)
ax.set_xlabel("1 indicates matched RMS or perfect change prediction")
for tag, names in [
    ("0.05", ["coarse", "linear", "constrained", "memory"]),
    ("0.0625", ["fast", None, "fastF", "fastM"]),
]:
    for j, k in enumerate(names):
        if k is None:
            continue
        x, y = float(c[k]["speed"]), float(d[k]["rel"])
        b.scatter(x, y, color=colors[j + 1], s=55)
        label = ["Raw", "Linear", "Fourier", "GRU"][j]
        b.annotate(
            label,
            (x, y),
            xytext=((-8 if j == 3 or x > 2.1 else 8), (-12 if j == 3 else 9 if k == "fastF" else 1)),
            textcoords="offset points",
            ha="right" if j == 3 or x > 2.1 else "left",
            fontsize=9,
        )
b.axvline(2, ls=":", color="#8899aa")
b.set(
    xlim=(1.65, 2.2),
    ylim=(0.17, 0.51),
    xlabel="Speed relative to detailed HNN (×)",
    ylabel="Mean relative error",
)
b.set_title(
    "B   Integration cost and waveform fidelity", loc="left", weight="bold", fontsize=12
)
for x, label in [(1.78, "0.05 ms"), (2.09, "0.0625 ms")]:
    b.text(x, 0.495, label, ha="center", weight="bold", color="#173b56")
for a in (ax, b):
    a.spines[["right", "top"]].set_visible(False)
    a.grid(axis="x", alpha=0.12)
    a.set_axisbelow(True)
fig.savefig(root / "state.png", dpi=190)
