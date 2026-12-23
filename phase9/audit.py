"""Recompute all external prediction scores using an ordered matcher."""

import csv, json
from pathlib import Path
import numpy as np

P = Path("phase9")
from fetch9 import C
rows = list(csv.DictReader(open(P / "scores.csv")))
cells = list(csv.DictReader(open(P / "cells.csv")))
assert len({r["donor"] for r in cells}) == len(cells)
assert not {
    str(r["donor"]) for r in json.load(open("phase7/sources.json"))["cases"]
} & {r["donor"] for r in cells}


def ev(x):
    return np.flatnonzero(np.diff(np.r_[False, x >= 0].astype(int)) == 1)


for cell in cells:
    name = cell["cell"]
    if not int(cell["used"]):
        continue
    with (
        np.load(C / (name + ".npz")) as arrays,
        np.load(C / (name + "-pred.npz")) as pred,
    ):
        for r in (r for r in rows if r["cell"] == name):
            idx = arrays["tag"] == r["protocol"]
            a = pred[r["arm"] + r["seed"]][idx]
            y = arrays["y"][idx]
            first = 16 if r["window"] == "post" else 0
            diff = (a - y)[:, first:]
            norm = y[:, first:].std(axis=1)
            valid = norm > 1e-12
            rel = np.mean(diff.std(1)[valid] / norm[valid]) if valid.any() else np.nan
            rms = np.sqrt((diff**2).mean(1)).mean()
            hits = total = 0
            for x, z in zip(a, y):
                p, t = ev(x), ev(z)
                p, t = p[p >= first], t[t >= first]
                total += len(p) + len(t)
                i = j = 0
                while i < len(p) and j < len(t):
                    if p[i] + 2 < t[j]:
                        i += 1
                    elif t[j] + 2 < p[i]:
                        j += 1
                    else:
                        hits += 1
                        i += 1
                        j += 1
            np.testing.assert_allclose(
                [rms, rel, 2 * hits / total if total else np.nan],
                [float(r[k]) for k in ["mV", "relative", "F1"]],
                rtol=1e-8,
                equal_nan=True,
            )
print(
    len(cells), "distinct donor identifiers.", len(rows) * 3, "external scores matched."
)
