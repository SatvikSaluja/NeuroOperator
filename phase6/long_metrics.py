"""Post hoc audit. Only the original long-v1 outputs are scored."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parent
d = root / "long-v1"


def arrays(study, split, key):
    files = sorted((root / study / "data").glob(split + "-*.npz"))
    assert files
    for f in files:
        with np.load(f) as z:
            yield z[key]


def params(study, split, key="p"):
    return set(map(tuple, np.vstack(list(arrays(study, split, key)))))


train = (
    params("cells-v1", "train")
    | params("cells-v1", "validation")
    | params("scale-v1", "pair")
)
for study in ["long-v1", "long-v2"]:
    test = params(study, "ring")
    print(study, len(test), len(train & test))
    assert len(test) == 4096 and not test & train
    train.update(test)
morph = params("morph-v1", "test", "scale")
assert len(morph) == 32 and not morph & (
    params("morph-v1", "train", "scale") | params("morph-v1", "validation", "scale")
)
y = np.vstack(list(arrays("long-v1", "ring", "y")))
print(
    "range",
    y.min(),
    y.max(),
    "mean and median span",
    np.ptp(y, axis=1).mean(),
    np.median(np.ptp(y, axis=1)),
)


def crossings(v):
    return np.flatnonzero((v >= 0) & (np.r_[-65, v[:-1]] < 0))


def metrics(a):
    err = a - y
    rr = lambda e: np.sqrt(np.mean(e**2, axis=1)).mean()
    relative = lambda ref: np.linalg.norm(err) / np.linalg.norm(ref)
    centered = y - y.mean(1, keepdims=True)
    ref = y[:, 1:-1]
    shifts = np.stack([a[:, i : i + 126] - ref for i in range(3)])
    ms = (shifts**2).mean(-1)
    local_savings = 0.0
    counts = np.zeros(3)
    near = np.zeros_like(y, dtype=bool)
    total = 0
    for j, (v, u) in enumerate(zip(a, y)):
        t, b = map(crossings, [v, u])
        # Assign samples within +/-1.5 ms of a true crossing to its nearest spike.
        # Shift a whole neighborhood at once; leave other samples untouched.
        if len(b):
            distances = abs(np.arange(1, 127)[:, None] - b[None, :])
            group = distances.argmin(1)
            active = distances.min(1) <= 3
            for i in range(len(b)):
                sq = (shifts[:, j, (group == i) & active] ** 2).sum(1)
                local_savings += sq[1] - sq.min()
        total += len(t) + len(b)
        dist = abs(t[:, None] - b[None, :])
        for h in range(3):
            r, c = linear_sum_assignment(np.where(dist <= h, dist, 100000))
            counts[h] += sum(dist[r, c] <= h)
        for pos in np.union1d(t, b):
            near[j, max(0, pos - 2) : pos + 3] = True
    return dict(
        rmse=rr(err),
        local_sse_saved=local_savings / (126 * ms[1].sum()),
        pooled_rmse=np.sqrt(np.mean(err**2)),
        rel=relative(y),
        centered_rel=relative(centered),
        mean_rel=(np.linalg.norm(err, axis=1) / np.linalg.norm(y, axis=1)).mean(),
        crop=np.sqrt(ms[1]).mean(),
        best_lag=np.sqrt(ms.min(0)).mean(),
        sse_saved=1 - ms.min(0).sum() / ms[1].sum(),
        spike_window_fraction=near.mean(),
        spike_sse=(err[near] ** 2).sum() / (err**2).sum(),
        f1_exact=2 * counts[0] / total,
        f1_half=2 * counts[1] / total,
        f1=2 * counts[2] / total,
    )


with (d / "seed.csv").open() as f:
    old = list(csv.DictReader(f))
rows = []
for s in [11, 29, 67]:
    with np.load(d / f"models/forecast-2304-{s}.npz") as z:
        a = z["pred"].reshape(y.shape)
    row = metrics(a)
    (r,) = [r for r in old if r["seed"] == str(s) and r["updates"] == "2304"]
    for k in ("rmse", "f1"):
        np.testing.assert_allclose(row[k], float(r[k]))
    rows.append(row)
with (d / "audit.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=["seed", *rows[0]], lineterminator="\n")
    w.writeheader()
    for s, r in zip([11, 29, 67], rows):
        w.writerow(dict(seed=s, **r))
for k in rows[0]:
    print(k, round(float(np.mean([r[k] for r in rows])), 6))
