import numpy as np, csv
from pathlib import Path

P = Path("phase12")
C = P / "cache"
keys = ["rmse", "relative", "F1", "F05"]


def save(name, rows):
    f = P / name
    with f.with_suffix(".part").open("w") as z:
        w = csv.DictWriter(z, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    f.with_suffix(".part").replace(f)


def stats(v, y, ids, events=None, truth=None):
    e = v - y
    assert np.isfinite(e).all()

    def crossings(z):
        return (z >= 0) & (np.c_[np.full(len(z), -65), z[:, :-1]] < 0)

    a = crossings(v) if events is None else events
    b = crossings(y) if truth is None else truth
    rows = []
    for u, w in zip(a, b):
        s, t = map(np.flatnonzero, (u, w))
        line = [len(s) + len(t)]
        for k in (2, 1):
            i = j = h = 0
            while i < len(s) and j < len(t):
                if s[i] < t[j] - k:
                    i += 1
                elif s[i] > t[j] + k:
                    j += 1
                else:
                    h += 2
                    i += 1
                    j += 1
            line.append(h)
        rows.append(line)
    z = np.array(rows)
    r = np.sqrt((e**2).mean(1))
    l = np.divide(
        e.std(1), y.std(1), out=np.full(len(y), np.nan), where=y.std(1) > 1e-12
    )
    return np.array(
        [
            [r[ids == i].mean(), np.nanmean(l[ids == i]), *z[ids == i].sum(0)]
            for i in np.unique(ids)
        ]
    )


def estimates(arr):
    a = np.stack(arr)
    n = a.shape[1]
    ix = np.random.default_rng(51).integers(n, size=(5000, n))
    counts = np.zeros((5001, n))
    counts[0] = 1
    np.add.at(counts, (np.arange(1, 5001)[:, None], ix), 1)
    z = counts @ a
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.concatenate([z[:, :, :2] / n, z[:, :, 3:] / z[:, :, 2:3]], 2)
    return np.mean(out, 0)


def summarize(name, models, contrasts):
    scores = {k: estimates(v) for k, v in models.items()}
    rows = []
    pairs = []
    for k, a in scores.items():
        rows.append(dict(model=k, **dict(zip(keys, a[0]))))
    for left, right in contrasts:
        a = scores[left] - scores[right]
        for j, key in enumerate(keys):
            v = a[1:, j]
            v = v[np.isfinite(v)]
            lo, hi = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
            pairs.append(
                dict(
                    left=left,
                    right=right,
                    metric=key,
                    change=a[0, j],
                    low=lo,
                    high=hi,
                    valid=len(v),
                )
            )
    save(name + ".csv", rows)
    save(name + "_pairs.csv", pairs)
    return scores
