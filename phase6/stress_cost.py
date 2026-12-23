import csv

import matplotlib.pyplot as plt
from base import run
from stress_model import models, np, read, root, torch

from evaluate import rmse, row, write


def seconds(f):
    return torch.load(f, weights_only=True)["seconds"]


def estimate():
    for seed in [11, 29, 67]:
        fit = 0
        for c in range(2):
            for name, f in [
                ("cells-v1", f"{c}-gru-{seed}-24-512-all"),
                ("scale-v1", f"matched1536-{c}-{seed}"),
                ("long-v1", f"{c}-{seed}-2304"),
                ("long-v2", f"{c}-{seed}-9216"),
            ]:
                fit += seconds(root / name / "models" / (f + ".pt"))
        yield fit, seconds(models / f"direct-{seed}.pt")


costs = np.array(list(estimate()))


def simcost(folder, group, n, key):
    v = 0
    for i in range(n):
        with np.load(root / folder / "data" / f"{group}-{i:04}.npz") as d:
            v += float(d[key])
    return v


solos = simcost("cells-v1", "train", 512, "cost") + simcost(
    "cells-v1", "validation", 96, "cost"
)
pairs = simcost("scale-v1", "pair", 1536, "seconds")
d = read("train")
train = {"direct": d["1.0_s"].sum() + d["4.0_s"].sum(), "frozen": solos + pairs}
for i, s in enumerate([11, 29, 67]):
    for j, k in enumerate(["frozen", "direct"]):
        row("setup", seed=s, method=k, training_s=costs[i, j], generation_s=train[k])
clock = []
for kind in ["sim", "ml"]:
    with (run / f"clock-{kind}.csv").open() as f:
        clock.extend(csv.DictReader(f))
fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")


def outputs(k, g):
    return np.stack([np.load(run / f"data/clock-{k}-{g}-{i}.npy") for i in range(12)])


for j, g in enumerate(["1.0", "4.0"]):
    ref = outputs("80", g)

    def elapsed(k):
        return np.mean(
            [float(r["seconds"]) for r in clock if r["method"] == k and r["gain"] == g]
        )

    num = elapsed("40")
    for k, color in zip(
        ["10", "20", "40", "80", "frozen", "direct"],
        ["#829cbd", "#5279a5", "#22507a", "#0e284d", "#037f61", "#bc542f"],
    ):
        t = elapsed(k)
        error = rmse(outputs(k, g), ref).mean()
        fit = costs[0, int(k == "direct")] if k in train else 0.0
        setup = fit + train.get(k, 0.0)
        row(
            "cost",
            gain=g,
            method=k,
            rmse_vs_80=error,
            ms=1000 * t,
            train_s=fit,
            generate_s=train.get(k, 0.0),
            speed_vs_40=num / t,
            break_even_40=np.ceil(setup / (num - t))
            if k in train and t < num
            else "NA",
        )
        for a, q in enumerate([0, 10000]):
            ax = axs[j, a]
            x = 1000 * (t + (setup / q if q else 0))
            ax.scatter(
                x,
                error,
                color=color,
                s=45,
                label=k if not k.isdigit() else k + " steps/ms",
            )
            ax.set(
                xlabel="CPU milliseconds / circuit",
                ylabel="RMSE vs 80 steps/ms (mV)",
                title=f"{g}× coupling · "
                + ("warm inference" if not q else "including setup over 10,000 calls"),
            )
            ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axs[0, 0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=6,
    frameon=False,
)
fig.savefig(run / "cost.png", dpi=175)
write()
