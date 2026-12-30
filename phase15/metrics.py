from common import *
import csv


def write(path, rows):
    f = path.with_suffix(".tmp")
    with f.open("w") as g:
        w = csv.DictWriter(g, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    f.replace(path)


def ci(x):
    x = np.array(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return [np.nan] * 3
    return [
        x.mean(),
        *np.quantile(
            np.random.default_rng(151).choice(x, (5000, len(x))).mean(1), [0.025, 0.975]
        ),
    ]


def center(y):
    return y - y.mean(-1, keepdims=True)


def metrics(y, v, dt, spike):
    out = dict(
        rmse=np.mean((y - v) ** 2) ** 0.5,
        rel=np.mean(
            np.linalg.norm(center(y) - center(v), axis=-1)
            / np.maximum(1e-12, np.linalg.norm(center(y), axis=-1))
        ),
    )
    if spike:

        def times(q):
            return np.flatnonzero((q[:-1] < 0) & (q[1:] >= 0)) * dt

        for tol in [1, 0.5]:
            n = hit = 0
            for a, b in zip(y, v):
                A, B = times(a), times(b)
                n += len(A) + len(B)
                j = 0
                for t in A:
                    while j < len(B) and B[j] < t - tol:
                        j += 1
                    if j < len(B) and B[j] <= t + tol:
                        hit += 1
                        j += 1
            out["f1_" + str(tol)] = 2 * hit / n if n else np.nan
    else:
        out.update(f1_1=np.nan, **{"f1_0.5": np.nan})
    return out
