"""Render frozen scores without invoking the simulator or fitting any model."""

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

p = Path("phase18")


def read(stem):
    return pd.read_csv(p / (stem + ".csv"))


blue = "#14607F"
gold = "#B35024"
ink = "#142D3D"
gray = "#6C7E88"
green = "#147562"
mpl.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C5CED2",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.titlesize": 12,
        "pdf.fonttype": 42,
    }
)
fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.7))
fig.subplots_adjust(
    left=0.15, right=0.96, hspace=0.62, wspace=0.46, top=0.83, bottom=0.13
)
fig.text(
    0.04,
    0.944,
    "Voltage prediction improved. Spike timing remained unreliable.",
    weight="bold",
    size=19,
)
fig.text(
    0.04,
    0.901,
    "Allen mouse long squares   /   97 independent donors   /   3 fitting and 2 held-out sweeps per donor   /   64 ms",
    size=11,
)
df = pd.concat([read("neural_fresh_summary"), read("overlay_fresh_summary")])
g = df[df.group == "all"].set_index("model")
a = axs[0, 0]
keys = ["gated", "direct", "gru", "fno", "double", "overlay_adex", "adex"]
labels = [
    "Gated residual",
    "Direct temporal",
    "GRU residual",
    "FNO residual",
    "Double RC",
    "Spike overlay",
    "Adaptive exp.",
]
colors = [green, blue, blue, blue, gray, gold, gold]
for j, k in enumerate(keys):
    z = g.loc[k]
    a.plot([z.lo, z.hi], [j, j], c=colors[j], lw=2)
    a.scatter(z["diff"], j, color=colors[j], s=33)
a.set_yticks(range(len(keys)), labels)
a.invert_yaxis()
a.axvline(0, ls="--", color=gray)
a.set_xlabel("Difference from fitted RC in mV (lower is better)")
a.set_title("A   Paired RMSE differences and 95% intervals")
a = axs[0, 1]
sub = read("strata_fresh").query("key=='stratum' and model=='gated'").iloc[0]
for j, x in enumerate([sub.sample_fraction, sub.sse_fraction]):
    a.barh(j, 1, color="#E2E9EA", height=0.44)
    a.barh(j, x, color=gold, height=0.44)
    a.text(x + 0.02, j, f"{x:.1%}", va="center", weight="bold")
a.set_yticks([0, 1], ["Samples", "Squared error"])
a.invert_yaxis()
a.set_xlim(0, 1)
a.set_xlabel("Fraction within −2 to +5 ms of a recorded spike")
a.set_title("B   Where the gated model missed")
a = axs[1, 0]
for j, k in enumerate(["gated", "overlay_near", "overlay_adex", "adex"]):
    a.barh(
        j - 0.16,
        g.loc[k].occurrence_f1,
        color=blue,
        height=0.29,
        label=None if j else "Occurrence",
    )
    a.barh(
        j + 0.16,
        g.loc[k].f2,
        color=gold,
        height=0.29,
        label=None if j else "Timing ±2 ms",
    )
a.set_yticks(
    range(4), ["Gated residual", "Nearest overlay", "AdEx overlay", "Adaptive exp."]
)
a.invert_yaxis()
a.set_xlim(0, 1)
a.legend(frameon=False, ncol=2, loc="upper right")
a.text(0.012, 0, "Both zero", va="center", size=9)
a.set_xlabel("F1 score")
a.set_title("C   Spike occurrence and timing")
a = axs[1, 1]
z = read("detection").query("group=='all'")
for k, l, c in [
    ("peak", "RC excursion", green),
    ("sd", "Ensemble spread", blue),
    ("mismatch", "RC fit error", gray),
]:
    r = z[z.score == k]
    a.plot(r.retained / r.n, r.risk, "o-", color=c, label=l, markersize=3)
a.set_xlabel("Fraction of sweeps retained")
a.set_ylabel("Mean RMSE (mV)")
a.legend(frameon=False)
a.set_title("D   Withholding high-risk predictions")
fig.text(
    0.04,
    0.036,
    "Intervals use donor bootstrap resampling. Timing F1 excludes double-silent pairs. Only the gated residual vs fitted RC was primary.",
    size=9,
)
fig.savefig(p / "confirmation.png", dpi=175)
