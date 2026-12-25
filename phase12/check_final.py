from stats12 import *
from scipy.optimize import linear_sum_assignment


def count(a, b):
    def idx(v):
        return np.flatnonzero(np.diff(np.r_[0, (v >= 0).astype(int)]) == 1)

    s, t = idx(a), idx(b)
    d = abs(s[:, None] - t)
    return [len(s) + len(t)] + [
        2 * int((d[linear_sum_assignment(np.where(d <= k, d, 1e6))] <= k).sum())
        for k in [2, 1]
    ]


bundle = np.load(P / "predictions.npz")
y = bundle["y"]
rows = []
for r in csv.DictReader((P / "final_seeds.csv").open()):
    n = r["model"].split("-")[1]
    s = r["seed"]
    v = bundle[f"pred-{n}-{s}"]
    N = np.linalg.norm
    e = v - y
    a, b, c = np.sum([count(z, q) for z, q in zip(v, y)], 0)
    res = [
        np.mean(N(e, axis=1) / np.sqrt(128)),
        np.mean(
            N(e - e.mean(1, keepdims=True), axis=1)
            / N(y - y.mean(1, keepdims=True), axis=1)
        ),
        b / a,
        c / a,
    ]
    np.testing.assert_allclose(res, [float(r[k]) for k in keys], atol=1e-10, rtol=0)
    rows.append(dict(model=r["model"], seed=s, **dict(zip(keys, res))))
models = {}
for r in rows:
    arm = r["model"]
    name = f"pred-{arm.split('-')[1]}-{r['seed']}"
    models.setdefault(arm, []).append(
        stats(bundle[name], y, np.tile(np.arange(128).repeat(4), 3))
    )
scores = {k: estimates(v) for k, v in models.items()}
for r in csv.DictReader((P / "final.csv").open()):
    np.testing.assert_allclose(
        scores[r["model"]][0], [float(r[k]) for k in keys], atol=1e-10
    )
for r in csv.DictReader((P / "final_pairs.csv").open()):
    d = (scores[r["left"]] - scores[r["right"]])[:, keys.index(r["metric"])]
    np.testing.assert_allclose(
        [d[0], *np.quantile(d[1:], [0.025, 0.975])],
        [float(r[k]) for k in ["change", "low", "high"]],
        atol=1e-10,
    )
print("Six synthetic prediction arrays and paired intervals verified")
