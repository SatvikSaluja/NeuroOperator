"""Paired, donor-clustered diagnostic intervals. No fitting or model selection."""

from common18 import *
import pandas as pd
from scipy.stats import rankdata

a = pd.read_csv(P / "repeatability.csv")
out = []
for n, b in a.groupby("ms"):
    for k in ["rmse", "rel", "f0.5", "f1", "f2", "f5", "count_mae", "latency"]:
        z = b.groupby("donor")[k].mean().dropna()
        lo, hi = np.quantile(
            np.random.default_rng(18001).choice(z, (10000, len(z))).mean(1),
            [0.025, 0.975],
        )
        out.append(
            dict(
                ms=n,
                metric=k,
                n=len(b),
                defined=b[k].count(),
                donors=len(z),
                mean=z.mean(),
                lo=lo,
                hi=hi,
            )
        )
write(P / "repeat_intervals.csv", out)
d = pd.read_csv(P / "risk.csv").sort_values(["donor", "sweep"])
assert (d.groupby("donor").size() == 2).all()
positive = d.rmse.to_numpy() > 8
N = d.donor.nunique()
rng = np.random.default_rng(18001)
cols = ["peak", "sd", "deviation", "mismatch", "distance"]
stats = []
for _ in range(100):
    ids = (2 * rng.integers(0, N, (100, N, 1)) + np.arange(2)).reshape(100, -1)
    z = positive[ids]
    n = z.sum(1)
    v = []
    for k in cols:
        r = rankdata(d[k].values[ids], axis=1)
        v.append(((z * r).sum(1) - n * (n + 1) / 2) / (n * (2 * N - n)))
    stats.extend(np.stack(v, 1))
stats = np.asarray(stats)
out = []
for k, v in zip(cols, stats.T):
    lo, hi = np.quantile(v, [0.025, 0.975])
    l, h = np.quantile(v - stats[:, 1], [0.025, 0.975])
    out.append(dict(score=k, lo=lo, hi=hi, minus_sd_lo=l, minus_sd_hi=h))
write(P / "risk_intervals.csv", out)
