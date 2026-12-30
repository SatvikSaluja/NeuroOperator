"""Render preregistered outcomes directly from CSV, no new statistical contrasts."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
ink = "#162d42"
teal = "#00786f"
blue = "#325db6"
brick = "#b64522"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0bfcb",
        "pdf.fonttype": 42,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.3))
fig.subplots_adjust(left=0.063, bottom=0.25, right=0.984, top=0.76, wspace=0.54)
fig.text(
    0.02,
    0.93,
    "Does choosing the next experiment from the last response improve recovery?",
    size=17,
    weight="bold",
)
fig.text(
    0.02,
    0.854,
    "Hodgkin–Huxley simulations (128 profiles) and Allen mouse recordings (63 donors)  •  Lower error is better",
    size=11,
)


def setup(ax, title, xtitle):
    ax.set_title(title, loc="left", pad=10, fontsize=11.7, fontweight="bold")
    ax.set_xlabel(xtitle, labelpad=8)
    ax.grid(axis="x", color="#dfe6ed", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)


def interval(ax, y, row, name, color):
    m = row[name]
    ax.errorbar(
        m,
        y,
        xerr=[[m - row.lo], [row.hi - m]],
        fmt="o",
        color=color,
        elinewidth=1.65,
        capsize=3,
        markersize=6,
    )


a = axes[0]
setup(a, "A   Error after fitting", "Additional measurements")
data = pd.read_csv(P / "feedback_means.csv")
for key, label, color, style in [
    ("fixed", "Fixed", ink, "o-"),
    ("frozen", "Frozen center", blue, "^--"),
    ("adaptive", "Feedback", teal, "s-"),
]:
    t = data[data.method == key]
    a.plot(np.arange(4), t.mae, style, color=color, label=label, lw=1.8, ms=5)
a.set_xticks(range(4), labels=[1, 2, 4, 8])
a.set_ylabel("Normalized parameter MAE")
a.legend(frameon=False, fontsize=8.5, loc="upper right")
a = axes[1]
setup(a, "B   Feedback − frozen", "Paired difference in MAE")
t = pd.read_csv(P / "feedback_vs_frozen.csv")
a.axvline(0, ls="--", color=ink, lw=1)
for j, r in (
    t[(t.comparator == "adaptive") & (t.metric == "mae")]
    .reset_index(drop=True)
    .iterrows()
):
    interval(a, 3 - j, r, "difference", teal if r["count"] == 4 else blue)
a.set_yticks([3, 2, 1, 0], labels=["1", "2", "4 (primary)", "8"])
a.set_ylim(-0.6, 3.6)
a.locator_params(axis="x", nbins=4)
a = axes[2]
setup(a, "C   Mouse voltage error", "Response-based − baseline RMSE (mV)")
a.axvline(0, ls="--", color=ink, lw=1)
t = pd.read_csv(P / "mouse_diff.csv")
t = t[
    (t.policy == "response")
    & (t.model == "net")
    & (t.metric == "rmse")
    & (t.group == "all")
].set_index("baseline")
labels = ["fixed", "random", "diverse"]
for j, q in enumerate(labels):
    interval(a, 2 - j, t.loc[q], "delta", brick)
a.set_ylim(-0.5, 2.5)
a.set_yticks([2, 1, 0], labels=[q.capitalize() for q in labels])
fig.text(
    0.02,
    0.046,
    "Bars show 95% paired bootstrap intervals over profiles or donors. The mouse analysis uses a separate response regressor. Secondary comparisons are exploratory.",
    size=9.3,
)
for ext in ["png", "pdf"]:
    fig.savefig(
        P / f"decisions.{ext}",
        dpi=190,
        metadata={"CreationDate": None} if ext == "pdf" else None,
    )
