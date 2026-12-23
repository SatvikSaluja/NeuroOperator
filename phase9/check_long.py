"""Independent all-trace check. Use ordered greedy spike matching at ±2 bins."""

from pathlib import Path
import csv
import numpy as np

root = Path("phase8")
rows = list(csv.DictReader((Path("phase9/long_scores.csv")).open()))
cache = root / "cache"
profiles = [
    np.load(cache / f"{name}{i}.npz")["p"]
    for name, n in [("L5train", 64), ("L5test", 24), ("replica", 96), ("depth", 576), ("long9",576)]
    for i in range(448 if name=="long9" else 0,n)
]
assert len(np.unique(profiles, axis=0)) == len(profiles)


def crossings(v):
    return np.flatnonzero(np.diff(np.r_[False, v >= 0].astype(int)) == 1)


for row in rows:
    f = np.load(cache / f"pred-{row['arm']}-{row['seed']}.npz")
    idx = ["step", "ramp", "noise", "synaptic", "all"].index(row["drive"])
    sl = slice(idx, None, 4) if idx < 4 else slice(None)
    a, y = f["v"][sl], f["y"][sl]
    diff = a - y
    rmse = np.sqrt((diff**2).mean(1)).mean()
    rel = (diff.std(1) / y.std(1)).mean()
    tp = total = 0
    for pred, true in zip(a, y):
        p, t = crossings(pred), crossings(true)
        total += len(p) + len(t)
        i = j = 0
        while i < len(p) and j < len(t):
            if p[i] < t[j] - 2:
                i += 1
            elif t[j] < p[i] - 2:
                j += 1
            else:
                tp += 1
                i += 1
                j += 1
    np.testing.assert_allclose(
        [rmse, rel, 2 * tp / total],
        [float(row[k]) for k in ("mV", "relative", "F1")],
        atol=1e-9,
        rtol=0,
    )
assert len(rows) == 45
print(
    len(rows) * 3,
    "scores matched.",
    len(profiles),
    "distinct gain vectors across checked splits.",
)
