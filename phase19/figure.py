from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

p = Path("phase19")


def load(k):
    return pd.read_csv(p / (k + ".csv"))


ink = "#153343"
blue = "#1D6788"
teal = "#107866"
red = "#AA4625"
gray = "#65737C"
plt.rcParams.update(
    {
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CFD8DB",
        "axes.spines.left": False,
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(13.3, 9.2))
fig.subplots_adjust(
    left=0.143, right=0.96, top=0.825, bottom=0.13, wspace=0.42, hspace=0.64
)
fig.text(
    0.044,
    0.935,
    "Averaging reduced voltage error and suppressed spikes",
    weight="bold",
    size=19,
)
fig.text(
    0.044,
    0.89,
    "Recorded current steps   /   64 ms windows   /   repeat analysis and external transfer tested separately",
    size=11,
)
labels = ["One trial", "Average", "Timing only", "Aligned"]
colors = [gray, blue, red, teal]
a = (
    load("rate_summary")
    .query("grid=='native' and label=='all'")
    .set_index("method")
    .loc[["template", "unaligned", "jitter", "aligned"]]
)
for ax, k, title, xlabel in zip(
    axes[0],
    ["occ", "rmse"],
    ["A   Did the prediction contain a spike?", "B   What did alignment cost?"],
    ["Predictions containing a spike (%)", "RMSE on a left-out trial (mV)"],
):
    vals = a[k].values * (100 if k == "occ" else 1)
    ax.barh(np.arange(4), vals, color=colors, height=0.52)
    ax.set_yticks(np.arange(4), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.22)
    for i, v in enumerate(vals):
        ax.text(
            v + 0.02 * max(vals),
            i,
            f"{v:.1f}" if k == "occ" else f"{v:.2f}",
            va="center",
        )
    ax.set_xlabel(xlabel)
    ax.set_title(title)
a = axes[1, 0]
b = load("evaluation_summary")
for k, c, title in [
    ("occurrence", blue, "Occurrence F1"),
    ("f2", red, "Timing F1 (±2 ms)"),
]:
    ns = [4, 8, 12, 24, 48, 96]
    y = [
        b[(b.model == f"multi-{n}-96-24-300-0") & (b["mode"] == "events")][k].iloc[0]
        for n in ns
    ]
    a.plot(range(6), y, "o-", lw=2, c=c, label=title)
a.set_xticks(range(6), ns)
a.legend(frameon=False, loc="center right")
a.set_ylim(0, 1)
a.set_xlabel("Training donors, fixed 300 updates")
a.set_title("C   Mouse learning curve on 46 other donors")
a = axes[1, 1]
b = load("replicate_summary")
for i, (m, k, label, c) in enumerate(
    [
        ("fitted", "voltage", "Fitted RC", gray),
        ("multi-96-96-24-300-0", "voltage", "Voltage head", blue),
        ("multi-96-96-24-300-0", "hybrid", "Rendered spikes", red),
        ("adex", "voltage", "AdEx", teal),
    ]
):
    r = b[(b.model == m) & (b["mode"] == k)].iloc[0]
    a.barh(i, r.rmse, height=0.53, color=c)
    a.text(r.rmse + 0.2, i, f"{r.rmse:.2f}", va="center")
a.set_yticks(range(4), ["Fitted RC", "Voltage head", "Rendered spikes", "AdEx"])
a.invert_yaxis()
a.set_xlim(0, 12.5)
a.set_xlabel("RMSE (mV)")
a.set_title("D   Frozen mouse model on 17 human subjects")
fig.text(
    0.046,
    0.043,
    "A–B use 247 native-rate queries from 53 donors, restricted to groups where every trial spiked. Timing only shifts an identical waveform.\nC scores the event head. D scores the voltage trace itself. Human transfer used 34 held-out sweeps.",
    fontsize=9,
)
fig.savefig(p / "results.png", dpi=180)
