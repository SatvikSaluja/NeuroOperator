"""One paired resample unit is one graph and stimulus draw."""

import matplotlib.pyplot as plt
from base import cfg, load, np, root, run
from wiring_score import names

from evaluate import rmse, row, scores, write

d = load("pair")
test = set(map(tuple, d["p"].reshape(-1, 4)))
assert len(test) == 2048
for folder, prefix in [
    ("scale-v1", "pair"),
    ("cells-v1", "train"),
    ("cells-v1", "validation"),
    ("long-v1", "ring"),
    ("long-v2", "ring"),
]:
    for f in (root / folder / "data").glob(prefix + "-*.npz"):
        with np.load(f) as z:
            assert not test.intersection(map(tuple, z["p"]))
n = len(d["p"])
assert len(np.unique(d["sparse_edges"], axis=0)) == n
assert np.all(d["full_edges"] == 4 * d["sparse_edges"])
for j in [0, 1]:
    for tag in ["sparse", "wrong"]:
        assert np.all((d[tag + "_edges"][:, j::2, :] > 0).sum(1) == 2)
boot = np.random.default_rng(7822).integers(n, size=(10000, n))


def bounds(v):
    return np.quantile(v[boot].mean(1), [0.025, 0.975])


def pull(k, s, name, field="pred"):
    with np.load(run / f"models/{k}-{s}-{name}.npz") as z:
        return z[field]


for k in cfg["snapshots"]:
    vals = {}
    freq = {}
    for name in names:
        y = d[name]
        for mode in ["online", "ignore", "forced"] + (
            ["wrong"] if name == "sparse" else []
        ):
            errors = []
            fs = []
            miss = []
            bias = []
            cell = []
            for seed in cfg["seeds"]:
                a = pull(
                    k,
                    seed,
                    mode if mode in ("wrong", "ignore") else name,
                    "forced" if mode == "forced" else "pred",
                )
                e = rmse(a, y)
                errors.append(e.mean(1))
                cell.append([e[:, ::2].mean(), e[:, 1::2].mean()])
                met = scores(a.reshape(-1, 128), y.reshape(-1, 128))
                row("seed", updates=k, graph=name, mode=mode, seed=seed, **met)
                fs.append(met["f1"])
                bias.append(met["pred_spikes"] / met["true_spikes"])
                if mode == "online" and name != "ring":
                    ref = y - d["ring"]
                    pred = a - pull(k, seed, "ring")
                    row(
                        "effects",
                        updates=k,
                        graph=name,
                        seed=seed,
                        reference_rms=np.sqrt(np.mean(ref**2)),
                        relative=np.linalg.norm(pred - ref) / np.linalg.norm(ref),
                        ratio=np.linalg.norm(pred) / np.linalg.norm(ref),
                    )
            v = vals[name, mode] = np.mean(errors, 0)
            lo, hi = bounds(v)
            row(
                "summary",
                updates=k,
                graph=name,
                mode=mode,
                rmse=v.mean(),
                low=lo,
                high=hi,
                f1=np.mean(fs),
                count_ratio=np.mean(bias),
                E=np.mean(cell, 0)[0],
                I=np.mean(cell, 0)[1],
            )
            for i, r in enumerate(v):
                row("cases", updates=k, graph=name, mode=mode, case=i, rmse=r)
    for name in names:
        controls = [(name, "ignore"), (name, "forced")]
        if name != "ring":
            controls.append(("ring", "online"))
        if name == "sparse":
            controls.append(("sparse", "wrong"))
        if name == "full":
            controls.append(("sparse", "online"))
        for key in controls:
            delta = vals[name, "online"] - vals[key]
            lo, hi = bounds(delta)
            row(
                "paired",
                updates=k,
                graph=name,
                reference=key[0],
                mode=key[1],
                delta=delta.mean(),
                low=lo,
                high=hi,
                wins=int((delta < 0).sum()),
                primary=int(k == 9216 and key[1] == "wrong"),
            )
    if k == 9216:
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        for idx, (mode, color, label) in enumerate(
            [
                ("online", "#087864", "Predicted feedback"),
                ("ignore", "#a84e2e", "No feedback"),
                ("forced", "#375b98", "Reference events"),
                ("wrong", "#874e89", "Incorrect graph"),
            ]
        ):
            for j, name in enumerate(names):
                if (name, mode) not in vals:
                    continue
                v = vals[name, mode]
                lo, hi = bounds(v)
                ax.errorbar(
                    j + (idx - 1.5) * 0.15,
                    v.mean(),
                    yerr=[[v.mean() - lo], [hi - v.mean()]],
                    color=color,
                    fmt="o",
                    capsize=3,
                    label=label if j == (2 if mode == "wrong" else 0) else None,
                )
        ax.set_xticks(range(4), ["Ring", "Rewired", "Sparse · scaled", "Sparse · full"])
        ax.set_ylabel("Voltage RMSE (mV)")
        ax.set_ylim(bottom=0)
        ax.spines[["right", "top"]].set_visible(False)
        fig.legend(loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        fig.savefig(run / "wiring.png", dpi=175)
write()
