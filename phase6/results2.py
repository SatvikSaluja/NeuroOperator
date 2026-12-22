"""Score all three seeds, preserving schedule dependence across cells and stimuli."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from base import cfg, guard, load, log, run, save
from feedback2 import integrate
from train2 import make_steps, model

from evaluate import compose, crossings, forecast, rmse, row, scores, write

arms = ["original", "random", "target", "random_spike", "target_spike"]


def f1(v):
    return 2 * v[..., 0] / np.maximum(v[..., 1], 1)


def detail(a, y):
    stats = []
    for x, z in zip(a, y):
        r = scores(x, z)
        stats.append([r["matches"], r["true_spikes"] + r["pred_spikes"]])
    return np.array(stats)


def paired(results):
    w = np.random.default_rng(6203).multinomial(64, np.full(64, 1 / 64), size=10000)
    for k in ["near", "pair", "four", "near_rmse", "pair_no", "four_no"]:
        values = {}
        for arm in arms:
            a = np.array(results[arm, k])
            if k == "near":
                values[arm] = (
                    f1(a.sum(1)).mean(),
                    f1(np.einsum("bn,snk->sbk", w, a)).mean(0),
                )
            else:
                values[arm] = (a.mean(), w @ a.mean(0) / 64)
        for cand, ref in [
            ("target", "random"),
            ("target_spike", "random_spike"),
            ("target_spike", "target"),
            ("random_spike", "random"),
            ("target", "original"),
            ("random", "original"),
        ]:
            main = k in ("near", "pair") and (cand, ref) == ("target", "random")
            alpha = 0.0125 if main else 0.025
            x, b = values[cand]
            y, d = values[ref]
            lo, hi = np.quantile(b - d, [alpha, 1 - alpha])
            row(
                "paired",
                endpoint=k,
                candidate=cand,
                control=ref,
                mean=x,
                control_mean=y,
                delta=x - y,
                low=lo,
                high=hi,
                primary=main,
                level=1 - 2 * alpha,
            )


@torch.no_grad()
def main():
    from collections import defaultdict

    results = defaultdict(list)
    test = load("test")
    assert np.all(test["extremes"][:, 0] < 0) and np.all(test["extremes"][:, 1] >= 0)
    mixed = load("mixed")
    nets = {k: load(k) for k in ["pair", "four"]}
    assert np.array_equal(nets["pair"]["x"], nets["four"]["x"][:, :2])
    for arm in arms:
        for seed in cfg["seeds"]:
            guard()
            ms = [model(j, arm, seed) for j in range(2)]
            estimates = []
            truth = []
            obj = {}
            for c, m in enumerate(ms):
                x, p, y = make_steps(test, c, "target", True)
                a = forecast(m, x, p)
                estimates.append(a.reshape(64, 2, -1))
                truth.append(y.reshape(64, 2, -1))
                for s, yp, yt in [
                    ("below", a[::2], y[::2]),
                    ("above", a[1::2], y[1::2]),
                    (
                        "mixed",
                        forecast(m, mixed["x"][:, c], mixed["p"][:, c]),
                        mixed["y"][:, c],
                    ),
                ]:
                    row(
                        "single",
                        arm=arm,
                        seed=seed,
                        cell=c,
                        split=s,
                        fire=np.mean(crossings(yp).any(-1)),
                        ref_fire=np.mean(crossings(yt).any(-1)),
                        **scores(yp, yt),
                    )
            a, y = np.concatenate(estimates, 1), np.concatenate(truth, 1)
            obj["near"] = a
            obj["near_truth"] = y
            results[arm, "near"].append(detail(a, y))
            results[arm, "near_rmse"].append(rmse(a, y).mean(1))
            for k, d in nets.items():
                solo = np.stack(
                    [
                        forecast(ms[j % 2], d["x"][:, j], d["p"][:, j])
                        for j in range(d["x"].shape[1])
                    ],
                    axis=1,
                )
                a = integrate(ms, d["x"], d["p"], True)
                if arm == "original" and seed == 11:
                    b, _ = compose(ms, d)
                    np.testing.assert_allclose(a, b, atol=0.01, rtol=0)
                obj[k] = a
                obj[k + "_truth"] = d["linked"]
                for setting, pred, ref in [
                    ("feedback", a, d["linked"]),
                    ("ignore", solo, d["linked"]),
                    ("solo", solo, d["y"]),
                ]:
                    row(
                        "circuit",
                        arm=arm,
                        seed=seed,
                        split=k,
                        mode=setting,
                        **scores(pred.reshape(-1, 128), ref.reshape(-1, 128)),
                    )
                results[arm, k].append(rmse(a, d["linked"]).mean(1))
                results[arm, k + "_no"].append(rmse(solo, d["linked"]).mean(1))
            save(
                run / "models" / f"forecast-{arm}-{seed}.npz",
                lambda w: np.savez_compressed(w, **obj),
            )
            print("scored", arm, seed, flush=True)
    paired(results)
    for arm in arms:
        for j in range(64):
            row(
                "cases",
                arm=arm,
                index=j,
                pair=np.mean(np.array(results[arm, "pair"])[:, j]),
                four=np.mean(np.array(results[arm, "four"])[:, j]),
                near_mv=np.mean(np.array(results[arm, "near_rmse"])[:, j]),
            )
    write()
    log("scored", arms=arms, seeds=cfg["seeds"])
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, k, heading in zip(
        axs,
        ["near", "near_rmse", "pair"],
        ["Threshold spike F1 ↑", "Threshold RMSE (mV) ↓", "E–I pair RMSE (mV) ↓"],
    ):
        for j, arm in enumerate(arms):
            a = np.array(results[arm, k])
            vals = f1(a.sum(1)) if k == "near" else a.mean(1)
            ax.scatter([j] * len(vals), vals, c="#527b89", s=21)
            ax.plot([j - 0.28, j + 0.28], [vals.mean()] * 2, color="#b75328", lw=3)
        ax.set_title(heading)
        ax.set_xticks(
            range(5),
            ["Original", "Random", "Target", "Random + spike", "Target + spike"],
            rotation=32,
            ha="right",
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylim(bottom=0)
    fig.savefig(run / "transfer.png", dpi=170)


if __name__ == "__main__":
    main()
