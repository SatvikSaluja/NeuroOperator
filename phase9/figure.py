"""Render the measured changes and sampling diagnostic without trial selection."""

from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np

p = Path(__file__).parent


def read(name):
    with (p / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


navy = "#172b42"
teal = "#00766e"
orange = "#ad481c"
plt.rcParams.update(
    {
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.titlecolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "font.size": 10,
    }
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]}
)
fig.subplots_adjust(left=0.19, right=0.96, top=0.73, bottom=0.2, wspace=0.39)
fig.text(
    0.03,
    0.9,
    "Better simulation accuracy did not transfer to recorded cells",
    weight="bold",
    size=17,
)
fig.text(0.03, 0.815, "A    Voltage error change, mV", weight="bold", size=12)
fig.text(0.61, 0.815, "B    Native crossings retained", weight="bold", size=12)
names = [
    "Simulated L5",
    "Human L2/3",
    "Human L5",
    "Mouse L2/3",
    "Mouse L5 spiny",
    "Mouse L5 aspiny",
    "Patch-seq 000008",
    "Patch-seq 000035",
]
codes = ["human23", "human5", "mouse23", "mouse5", "mouse5a", "DANDI", "DANDI35"]
long = next(
    r
    for r in read("long_pairs")
    if r["arm"] == "cosine-7200"
    and r["control"] == "constant-2400"
    and r["metric"] == "mV"
)
ext = {
    r["group"]: float(r["delta"])
    for r in read("transfer_pairs")
    if r["arm"] == "cosine" and r["metric"] == "mV" and r["protocol"] == "Long Square"
}
changes = [float(long["delta"])] + [ext[k] for k in codes]
for i, d in enumerate(changes):
    color = teal if d < 0 else orange
    a.plot([0, d], [i, i], lw=2, c=color)
    a.scatter([d], [i], color=color, zorder=5)
    a.text(
        d + 0.18,
        i - 0.39 if i == 0 else i,
        f"{d:+.2f}",
        va="center",
        color=color,
        weight="bold",
    )
a.axvline(0, color=navy, lw=0.8)
a.set_yticks(range(8), names)
a.set_ylim(7.6, -0.8)
a.set_xlim(-4.6, 1.65)
a.set_xticks([-4, -3, -2, -1, 0, 1])
a.set_xlabel("7,200 cosine updates minus 2,400 updates")
rates = [1000, 2000, 4000, 8000, 16000]
for c, color in [(0, orange), (-10, navy), (-20, teal)]:
    grid = {
        r["hz"]: 100 * float(r["recall"])
        for r in read("grid_summary")
        if r["group"] == "mouse5a" and int(r["cut"]) == c
    }
    b.plot(
        range(5),
        [grid[str(h)] for h in rates],
        label=f"{c} mV",
        marker="o",
        lw=2,
        color=color,
    )
b.set_xticks(range(5), ["1", "2", "4", "8", "16"])
b.set_yticks(range(0, 101, 25), [f"{i}%" for i in range(0, 101, 25)])
b.set_ylim(-3, 107)
b.legend(loc="lower right", frameon=False)
b.set_xlabel("Mouse L5 aspiny sampling rate (kHz)")
for ax in [a, b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
fig.text(
    0.03,
    0.028,
    "A    Four simulated drives and recorded current steps. External comparisons are exploratory.     B    Ten Allen donors, first 56 ms.",
    size=9,
)
fig.savefig(p / "transfer.png", dpi=175)
