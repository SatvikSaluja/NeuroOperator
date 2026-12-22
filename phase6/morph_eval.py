"""Held-out morphology scores. Bootstrap whole cell identities, retaining all their stimuli."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from base import cfg, guard, load, log, run
from morph_fit import arms, build, constants, file, inputs

from evaluate import rmse, row, scores, write


@torch.no_grad()
def main():
    d = {k: load(k) for k in cfg["splits"]}
    fingerprints = np.concatenate([v["scale"] for v in d.values()])
    assert len(np.unique(fingerprints, axis=0)) == len(fingerprints)
    stats = constants(d["train"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, split, title in zip(
        axes,
        ["test", "shift"],
        ["New cell configurations", "Shifted dendritic geometry"],
    ):
        data = d[split]
        y = data["y"]
        n = len(y)
        width = y.shape[-1]
        rng = np.random.default_rng(13642)
        sample = rng.integers(n, size=(10000, n))
        est = {}
        for k, arm in enumerate(arms):
            guard()
            x = inputs(data, arm, stats[arm])
            vals = []
            f1 = []
            for seed in cfg["seeds"]:
                s = torch.load(file(arm, seed), weights_only=True)
                assert len(s["history"]) == cfg["epochs"]
                m = build()
                m.load_state_dict(s["weights"])
                m.eval()
                a = (m(x).numpy() * 30 - 65).reshape(y.shape)
                vals.append(rmse(a, y))
                met = scores(a.reshape(-1, width), y.reshape(-1, width))
                row(
                    "seed",
                    split=split,
                    arm=arm,
                    seed=seed,
                    train_s=s["seconds"],
                    best_epoch=s["epoch"],
                    **met,
                )
                f1.append(met["f1"])
                for j, kind in enumerate(cfg["stimuli"]):
                    mask = data["kind"] == j
                    row(
                        "family",
                        split=split,
                        arm=arm,
                        seed=seed,
                        family=kind,
                        **scores(a[mask], y[mask]),
                    )
            percell = np.mean(vals, axis=(0, 2))
            est[arm] = percell
            for i, r in enumerate(percell):
                row(
                    "cell",
                    split=split,
                    arm=arm,
                    case=i,
                    rmse=r,
                    threshold=data["probe"][i, 3],
                    **{
                        name: data["scale"][i, j]
                        for j, name in enumerate(
                            ["apical", "basal", "diameter", "capacitance", "na", "k"]
                        )
                    },
                )
            baseline = percell - est["blind"]
            lo, hi = np.quantile(baseline[sample].mean(1), [0.025, 0.975])
            row(
                "summary",
                split=split,
                arm=arm,
                n=n,
                rmse=percell.mean(),
                f1=np.mean(f1),
                delta=baseline.mean(),
                low=lo,
                high=hi,
                better=int((baseline < 0).sum()),
            )
            print(
                split,
                arm,
                round(percell.mean(), 3),
                round(np.mean(f1), 3),
                round(baseline.mean(), 3),
                [round(lo, 3), round(hi, 3)],
            )
            ax.scatter(
                k + np.linspace(-0.13, 0.13, n),
                percell,
                s=12,
                color="#577981",
                alpha=0.65,
            )
            ax.plot([k - 0.22, k + 0.22], [percell.mean()] * 2, lw=3, color="#c85824")
        for u, v in [("probe", "physical"), ("proxy", "physical"), ("proxy", "probe")]:
            z = est[u] - est[v]
            lo, hi = np.quantile(z[sample].mean(1), [0.025, 0.975])
            row(
                "exploratory",
                split=split,
                candidate=u,
                control=v,
                mean=z.mean(),
                low=lo,
                high=hi,
            )
        ax.set(
            xticks=list(range(4)),
            xticklabels=["Blind", "Physical", "Probe", "Proxy"],
            title=title,
            ylabel="Cell mean voltage RMSE (mV)",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
        row(
            "cost",
            split=split,
            probe_s_per_cell=data["probe_cost"].mean(),
            reference_s_per_query=data["cost"].mean(),
            probe_solves_per_cell=12,
        )
    write()
    fig.savefig(run / "comparison.png", dpi=180)
    log("morph_eval", arms=arms)


if __name__ == "__main__":
    main()
