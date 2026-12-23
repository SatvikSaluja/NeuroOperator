"""Reconstruction of primary comparisons directly from cached voltage predictions."""

import csv
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent


def rows(d, name):
    with (d / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check(key, arms, count, pattern, dataset, truth):
    d = root / key
    ref = []
    for i in range(count):
        with np.load(d / f"data/{dataset}-{i:04}.npz") as f:
            ref.append(f[truth])
    ref = np.stack(ref)
    results = {}
    meta = rows(d, "seed")
    for arm in arms:
        values = []
        for seed in (11, 29, 67):
            with np.load(d / "models" / f"{pattern}-{arm}-{seed}.npz") as f:
                v = f["online"]
                assert np.isfinite(v).all() and f["audit"] < 1e-6
                vals = np.linalg.norm(v - ref, axis=2).mean(1) / np.sqrt(ref.shape[-1])
                values.append(vals)
        results[arm] = np.mean(values, axis=0)
        want = [
            float(r["rmse"])
            for r in meta
            if r["arm"] == arm
            and r["mode"] == "online"
            and r.get("task", "standard") == "standard"
        ]
        np.testing.assert_allclose(np.mean(want), results[arm].mean())
    (row,) = [r for r in rows(d, "paired") if r["primary"] == "1"]
    gap = results[row["arm"]] - results[row["control"]]
    np.testing.assert_allclose(gap.mean(), float(row["delta"]))
    assert int((gap < 0).sum()) == int(row["wins"])
    print(key, len(gap), gap.mean())
    files = (
        sorted((d / "data").glob("*.npz"))
        + sorted((d / "models").glob("*.pt"))
        + sorted((d / "models").glob("*.npz"))
    )
    (d / "cache.sha256").write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest()
            + "  "
            + str(p.relative_to(d))
            + "\n"
            for p in files
        )
    )
    return results


def main():
    a = check(
        "count-v1",
        ["solo", "donor", "count", "uniform", "shuffled", "matched"],
        256,
        "double-standard",
        "mixedring",
        "standard",
    )
    b = check(
        "scale-v1",
        ["original", "solo384", "matched384", "solo1536", "matched1536"],
        128,
        "out",
        "ring",
        "y",
    )
    d = root / "scale-v1"
    for r in rows(d, "coverage"):
        cases = [
            v
            for v in rows(d, "risk")
            if v["group"] == r["group"] and v["method"] == r["method"]
        ]
        assert len(cases) == 128
        assert sum(float(v["error"]) <= float(v["upper"]) for v in cases) == int(
            r["covered"]
        )
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, data, base, title in zip(
        axs,
        [a, b],
        ["donor", "matched384"],
        ["8 cells · change from isolated donors", "16 cells · change from matched 384"],
    ):
        ax.axvline(0, color="0.55", lw=1)
        labels = []
        for name, v in data.items():
            if name == base:
                continue
            diff = v - data[base]
            lo, hi = np.quantile(
                np.random.default_rng(930).choice(diff, (10000, len(diff))).mean(1),
                [0.025, 0.975],
            )
            m = diff.mean()
            ax.errorbar(
                m,
                len(labels),
                xerr=[[m - lo], [hi - m]],
                fmt="o",
                capsize=4,
                color="#206760" if m < 0 else "#bd5830",
            )
            labels.append(
                name.replace("384", " 384").replace("1536", " 1536").capitalize()
            )
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            title=title,
            xlabel="Paired change in voltage RMSE (mV)",
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(
        "Negative favors the candidate. Intervals resample whole schedules (95%).",
        fontsize=10,
    )
    fig.savefig(d / "comparisons.png", dpi=180)


if __name__ == "__main__":
    main()
