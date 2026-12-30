"""Check unique inputs and saved output counts. Recompute evidence without the training or selection modules."""

import csv
from pathlib import Path
import numpy as np

P = Path("phase15")
C = P / "cache"


def table(f):
    with (P / f).open() as g:
        return list(csv.DictReader(g))


def check():
    names = set()
    calls = 0
    for d in (10, 20, 30):
        for loc, n in [
            ("default", 2),
            ("truth", 48),
            ("hybrid", 32),
            ("abc", 32),
            ("cma", 32),
        ]:
            for i in range(n):
                for dt in (0.025, 0.0125):
                    for h in (0.001, 0.0001):
                        names.add(f"{d}-{i}-{loc}-{dt}-{h}.npz")
                        calls += 5 * (
                            1
                            + 2
                            * d
                            * (1 + int(loc == "default" and dt == 0.025 and h == 0.001))
                        )
    assert names == {f.name for f in (C / "jac").glob("*.npz")}
    print(
        len(names),
        "unique sensitivity archives,",
        calls,
        "nominal simulated traces, excluding retries and duplicated computation",
    )
    assert len(table("half.csv")) == 1248
    for row in table("replay.csv"):
        if row["check"].startswith("default"):
            continue
        assert int(row["n"]) == 32 and float(row["max_diff"]) < 1e-5
    assert len(table("paired.csv")) == 3968
    assert len(table("checkpoints.csv")) == 96
    assert all(int(z["overlap"]) == 0 for z in table("splits.csv"))
    for s in ["lv", "hh", "heat", "hnn"]:
        for m in ["fno", "gru", "secant", "tcn", "ode", "deeponet"]:
            assert len(table(f"raw/{s}-{m}.csv")) == 336
    rmse = []
    rel = []
    regret = []
    verified = []
    choices = table("raw/hnn-secant-choices.csv")
    for i in range(1000, 1024):
        with np.load(C / f"hnn-{i}-0.5-64.npz") as f:
            y, J = f["y"][1:], f["J"]
        v = (
            sum(
                np.load(C / f"pred-hnn-secant-{s}-{i}-0.5-64.npz")["y"]
                for s in [11, 29, 67]
            )
            / 3
        )
        rmse.append(np.sqrt(np.sum((v - y) ** 2) / y.size))
        rel.append(
            np.mean(
                [
                    np.linalg.norm((p - q) - (p - q).mean())
                    / np.linalg.norm(q - q.mean())
                    for p, q in zip(v, y)
                ]
            )
        )
        row = next(
            r
            for r in choices
            if r["i"] == str(i)
            and r["mode"] == "base"
            and r["method"] == "calibrated"
            and r["study"] == "id"
        )
        k = int(row["choice"])
        # Independent implementation via singular values, conditioned on initial observation.
        _, s, V = np.linalg.svd(J[0], full_matrices=False)
        X = J[1:] @ V[-5:].T / np.sqrt(1600 + s[-5:] ** 2)
        u = np.log1p(np.linalg.svd(X, compute_uv=False) ** 2).sum(1)
        regret.append(u.max() - u[k - 1])
        verified.append(float(row["regret"]))
    np.testing.assert_allclose(regret, verified, atol=1e-8)
    ref = next(
        r
        for r in table("ensemble.csv")
        if (r["system"], r["study"], r["model"]) == ("hnn", "id", "secant")
    )
    for key, x in [("rmse", rmse), ("rel", rel)]:
        np.testing.assert_allclose(np.mean(x), float(ref[key]), atol=1e-10)
        print(key, np.mean(x))
    print("Recomputed HNN calibrated regret", np.mean(regret))


if __name__ == "__main__":
    check()
