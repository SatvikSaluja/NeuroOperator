from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

p = Path("phase20")
a = pd.read_csv(p / "cross.csv").query(
    "seed=='mean' and part=='all' and mode=='rolling'"
)
colors = ["#566576", "#007d70", "#aa511e"]
labels = ["Neural, peak", "Neural, window", "Forest, window"]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
for ax, (scope, title) in zip(axes, [("evaluation", "Mouse"), ("replicate", "Human")]):
    sub = a[a.scope == scope].set_index("policy")
    x = np.arange(4)
    for j, code in enumerate(["NNG", "NNW", "FFW"]):
        y = sub.loc[code, ["pooled0.5", "pooled1", "pooled2", "pooled5"]].to_numpy(
            float
        )
        ax.bar(x + (j - 1) * 0.245, y, 0.215, color=colors[j], label=labels[j])
        ax.text(
            2 + (j - 1) * 0.245,
            y[2] + 0.01,
            f"{y[2]:.3f}".lstrip("0"),
            ha="center",
            fontsize=8,
            color=colors[j],
        )
    ax.set_title(
        f"{title}  ·  {int(sub.n.iloc[0])} forecasts", loc="left", fontsize=12, pad=10
    )
    ax.set_xticks(x, ["±0.5", "±1", "±2", "±5"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e7ec")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Timing tolerance (ms)")
axes[0].set_ylabel("Pooled event F1")
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
)
fig.suptitle(
    "Timing gains depend on the scoring tolerance",
    fontsize=15,
    x=0.08,
    ha="left",
    weight="bold",
)
fig.subplots_adjust(bottom=0.24, top=0.78, left=0.08, right=0.98)
fig.savefig(p / "tolerances.png", dpi=170)
