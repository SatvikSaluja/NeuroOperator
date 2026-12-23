import csv
from pathlib import Path

import matplotlib.pyplot as plt

d = Path(__file__).parent / "count-v1"


def draw(ax, key, field, label, color, arm=None):
    with (d / (key + ".csv")).open() as f:
        r = [a for a in csv.DictReader(f) if not arm or a["arm"] == arm]
    x, y, lo, hi = [
        [float(a[k]) for a in r] for k in ["delay_ms", field, "low", "high"]
    ]
    ax.plot(x, y, "o-", label=label, color=color)
    ax.fill_between(x, lo, hi, color=color, alpha=0.12)


fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
draw(axes[0], "delays", "rms_mV", "Simulator", "#22587c")
draw(axes[1], "delay_effect", "relative", "Pair events", "#0c7362", "matched")
draw(axes[1], "delay_effect", "relative", "Uniform times", "#be5927", "uniform")
axes[0].set(
    ylabel="RMS voltage change (mV)", ylim=(0, 23), title="The effect grows with delay"
)
axes[1].set(
    ylabel="Relative error on the change",
    ylim=(0, 1.08),
    title="Small delays are harder to predict",
)
axes[1].axhline(1, ls="--", color=".4", label="Predict no change")
axes[1].legend(frameon=False, loc="lower left")
for a in axes:
    a.set_xticks([0.5, 1, 2, 4])
    a.set_xlabel("Requested delay (ms)")
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(d / "timing.png", dpi=180)
