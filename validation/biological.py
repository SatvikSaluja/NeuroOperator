from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from settings import RESULTS as out


def cohort(name):
    return pd.read_csv(out / (name + ".csv")).query("group=='5_aspiny'")


sampling = cohort("sampling")
rates = cohort("rates")
rates.index = rates.arm.str[1:].astype(int)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax, key, title in zip(
    axes,
    ["retention", "recall"],
    ["Raw crossings retained (%)", "Consensus peaks matched (%)"],
):
    ax.plot(sampling.rate.astype(str), 100 * sampling[key], marker="o", color="#00786c")
    ax.set_ylim(0, 105)
    ax.set_title(title)
ax = axes[-1]
ax.errorbar(
    rates.index.astype(str),
    rates.change,
    yerr=[rates.change - rates.family_lo, rates.family_hi - rates.change],
    fmt="o",
    color="#67539c",
)
ax.axhline(0.05, color="darkred", ls="--", label="0.05 margin")
ax.set_title("Excess forecast MAE vs 50 kHz")
ax.legend()
for ax in axes:
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlabel("History rate (kHz)")
fig.suptitle("Historical L5 aspiny · 19 identifiers · 291 acquisition-index queries")
fig.savefig(out / "biology.png", dpi=150)
