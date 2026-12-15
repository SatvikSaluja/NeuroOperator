"""Regenerate the README chart from measured Phase V CPU timings."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parents[1]
with (root / "phase5/results/timing.csv").open() as f:
    rows = {r["method"]: r for r in csv.DictReader(f)
            if r["n_error"] == "256" and float(r["error"]) > 0}

fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
ax.set(xscale="log", yscale="log", xlim=(1.25, 340), ylim=(1.3e-8, 2.3))
ax.set_xticks([2, 5, 10, 20, 50, 100, 250])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
ax.set_yticks([1, .01, .0001, .000001, .00000001])
ax.set_yticklabels(["1", "0.01", "0.0001", "10⁻⁶", "10⁻⁸"])
ax.tick_params(which="both", length=0, labelsize=11, pad=7)
ax.spines[:].set_visible(False)
ax.grid(color="#dfe6ec", linewidth=.8)
ax.set_axisbelow(True)
ax.set_xlabel("Speedup over stock HNN-Core  →", labelpad=9, fontsize=12)
ax.set_ylabel("Mean relative error  (lower is better)", labelpad=10, fontsize=12)
ax.set_title("Cortical dipole prediction   /   256 test cases  ·  24 CPU timing cases",
             loc="left", fontsize=14, color="#163650", pad=12, weight="bold")

def xy(k):
    return float(rows[k]["stock_speed"]), float(rows[k]["error"])

front = sorted(xy(k) for k, r in rows.items() if r["frontier"] == "True")
ax.plot(*zip(*front), color="#167e7c", lw=1.7, zorder=1)
labels = {"P4": ("Phase IV", 10, -14), "p34": ("Adaptive solver", 14, 0),
          "tight8net": ("Best neural hybrid", -135, 7),
          "reference": ("Optimized reference grid", 14, 6),
          "D20net": ("Fixed-step hybrid", 44, -31)}
for k, r in rows.items():
    color = "#167e7c" if r["frontier"] == "True" else "#99abbe"
    if k in labels:
        name, dx, dy = labels[k]
        if k.endswith("net"):
            color = "#c04f16"
        ax.annotate(name, xy(k), xytext=(dx, dy), textcoords="offset points",
                    fontsize=11, va="center", weight="bold", color="#153952",
                    arrowprops=dict(arrowstyle="-", color="#657f95", lw=.9),
                    bbox=dict(fc="white", ec="none", pad=1), zorder=6)
    ax.scatter(*xy(k), s=72 if k in labels else 34, c=color, edgecolors="white",
               lw=.7, zorder=5 if k in labels else 3)
ax.text(.97, .15, "Teal line: Pareto frontier", transform=ax.transAxes,
        color="#126c68", ha="right", fontsize=11)
fig.savefig(root / "docs/pareto.png", dpi=170)
