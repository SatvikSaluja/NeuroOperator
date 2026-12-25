"""Independent recomputation from the locked raw arrays and scorer output."""

from pathlib import Path
import csv
import numpy as np
from scipy.optimize import linear_sum_assignment

old = np.load("phase8/cache/pred-cosine-7200-11.npz")
new = np.load("phase10/cache/cold-pred-11.npz")
y = old["y"]
assert np.array_equal(y, new["y"])


def crossings(x):
    return np.flatnonzero((x >= 0) & (np.r_[-65, x[:-1]] < 0))


def f1(a, b, tol):
    h = n = 0
    for x, z in zip(a, b):
        i, j = crossings(x), crossings(z)
        n += len(i) + len(j)
        if len(i) and len(j):
            d = np.abs(i[:, None] - j[None, :])
            r, c = linear_sum_assignment(np.where(d <= tol, d, 10**6))
            h += int((d[r, c] <= tol).sum())
    return 2 * h / n if n else float("nan")


rows = []
labels = ["step", "ramp", "noise", "synaptic", "all"]
for m in ("mV", "relative", "F1_1ms", "F1_0.5ms"):
    for k, label in enumerate(labels):
        idx = np.arange(len(y)) if k == 4 else np.arange(k, len(y), 4)
        for model, a in [("warm", old["v"]), ("cold", new["pred"])]:
            e = a[idx] - y[idx]
            value = {
                "mV": np.sqrt((e * e).mean(1)).mean(),
                "relative": (e.std(1) / y[idx].std(1)).mean(),
                "F1_1ms": f1(a[idx], y[idx], 2),
                "F1_0.5ms": f1(a[idx], y[idx], 1),
            }[m]
            rows.append(dict(metric=m, drive=label, model=model, value=value))
published = list(csv.DictReader(open("phase10/cache/cold-scores-11.csv")))
for r in published:
    if r["drive"] == "all":
        for metric, col in [
            ("mV", "mV"),
            ("relative", "relative"),
            ("F1_1ms", "F1"),
            ("F1_0.5ms", "F05"),
        ]:
            q = next(
                x
                for x in rows
                if x["model"] == "cold"
                and x["drive"] == "all"
                and x["metric"] == metric
            )
            np.testing.assert_allclose(q["value"], float(r[col]), rtol=1e-9, atol=1e-9)
with open("phase10/cold-comparison.csv", "w") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("Independent cold and warm comparisons:", len(rows), "checks.")
