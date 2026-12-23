"""Conditional on the three fixed checkpoints. Resample paired schedules."""

import csv
import matplotlib.pyplot as plt
from base import np, root, run, cfg
from evaluate import scores
from stress_model import models, read

out = root / "check-v1"
rng = np.random.default_rng(933086)
counts = rng.multinomial(64, np.ones(64) / 64, 10000)
rows = []
for split, gains in [("test", cfg["gain"]), ("mid", [2.5, 3, 3.5])]:
    d = read(split)
    for g in gains:
        k = str(float(g))
        vals = []
        for seed in cfg["seeds"]:
            a = np.load(models / f"{split}-16-{k}-frozen-{seed}.npz")["a"]
            vals.append([scores(v, y) for v, y in zip(a, d[k])])

        def stat(key):
            return np.array([[v[key] for v in arm] for arm in vals])

        def calc(w):
            err = (w @ stat("rmse").mean(0)) / 64
            f = (
                2
                * (w @ stat("matches").T)
                / (w @ (stat("true_spikes") + stat("pred_spikes")).T)
            ).mean(-1)
            return err, f

        e, f = calc(np.ones(64))
        a, b = calc(counts)
        rows.append(
            [g, e, *np.percentile(a, [2.5, 97.5]), f, *np.percentile(b, [2.5, 97.5])]
        )
r = np.array(sorted(rows))
np.savetxt(
    out / "boundary.csv", r, delimiter=",", header="gain,rmse,low,high,f1,low,high"
)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for ax, j, label, limit in zip(
    axes, [1, 4], ["Mean cell RMSE (mV)", "Spike F1 (±1 ms)"], [10, 0.9]
):
    assert np.all(np.diff(r[:, j]) * (1 if j == 1 else -1) > 0)
    ax.plot(r[:, 0], r[:, j], "o-")
    ax.fill_between(r[:, 0], r[:, j + 1], r[:, j + 2], alpha=0.2)
    ax.axhline(limit, color="firebrick", ls="--")
    ax.set(xlabel="Coupling multiplier", ylabel=label)
fig.savefig(out / "boundary.png", dpi=170)
cost = {
    (float(v["gain"]), v["method"]): v for v in csv.DictReader(open(run / "cost.csv"))
}
with (out / "routing.csv").open("w") as file:
    w = csv.writer(file, lineterminator="\n")
    w.writerow(["method", "mV", "warm_ms", "10k_ms", "100k_ms"])
    for method in ["10", "20", "40", "80", "direct", "frozen", "route", "firstpass"]:
        a, b = (
            ("frozen", "40") if method in ("route", "firstpass") else (method, method)
        )
        l, h = cost[1, a], cost[4, b]
        err, ms = [(float(l[key]) + float(h[key])) / 2 for key in ("rmse_vs_80", "ms")]
        if method == "firstpass":
            ms += float(cost[4, "frozen"]["ms"]) / 2
        setup = float(l["train_s"]) + float(l["generate_s"])
        w.writerow([method, err, ms, ms + setup / 10, ms + setup / 100])
