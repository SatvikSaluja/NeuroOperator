"""Independent actual-trace check using optimal bipartite assignment and saved weights."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from forecast import forecast
from window import window_decode
from itertools import combinations
from base19 import cells, C, P, guard, json


def matches(a, b, tol):
    cost = (abs(a[:, None] - b[None, :]) <= tol * 2).astype(int)
    return cost[linear_sum_assignment(cost, maximize=True)].sum()


def recordings():
    approved = set(pd.read_csv(P / "split.csv").query("role=='evaluation'").donor)
    for r, z in cells("fresh"):
        if r["donor"] in approved:
            yield str(r["donor"]), r["order"], z
    for r in json.load(open(P / "replicate_manifest.json")):
        if r["eligible"]:
            with np.load(C / (r["subject"] + ".npz")) as z:
                yield r["subject"], r["order"], dict(z)


root = Path("phase20")
g = pd.read_csv(root / "cross_trials.csv", dtype={"donor": str}, keep_default_na=False)
g = (
    g[(g.seed == "mean") & (g["mode"] == "rolling")]
    .set_index(["donor", "sweep", "policy"])
    .sort_index()
)
v = pd.read_csv(root / "online_trials.csv", dtype={"donor": str}, low_memory=False)
v = v[(v.method == "split") & (v["mode"] == "rolling")].set_index(["donor", "sweep"])
tested = 0
for donor, order, z in recordings():
    guard()
    for (d, sweep), r in v.loc[[donor]].iterrows():
        fit = [order.index(s) for s in r.fit.split()]
        j = order.index(sweep)
        pred = forecast(z["a"][fit], z["y"][fit, :128], z["a"][j], z["y"][j, :15])
        y = z["y"][j, :128]
        actual = np.flatnonzero((y[1:] >= 0) & (y[:-1] < 0)) + 1
        np.testing.assert_allclose(
            np.sqrt(np.mean((y - pred["voltage_mV"]) ** 2)), r.rmse, atol=2e-5
        )
        np.testing.assert_allclose(pred["occurrence"], r.prob, atol=2e-5)
        for policy, u in g.loc[(d, sweep)].iterrows():
            b = np.array([int(i) for i in u.times.split()])
            if policy == "NNW":
                np.testing.assert_array_equal(b, pred["event_bins"])
            assert len(b) == u.k and len(actual) == u.n
            for tol in [0.5, 1, 2, 5]:
                assert matches(actual, b, tol) == u["tp" + str(tol)]
        tested += 1
assert tested == len(v) == 882
rng = np.random.default_rng(191)
for _ in range(3):
    a = rng.random(128)
    a[:16] = 0
    w = np.array([a[max(i - 4, 0) : i + 5].sum() for i in range(128)])
    assert len(window_decode(0, a)) == 0
    assert len(window_decode(14, a)) == 13
    assert np.isclose(
        w[window_decode(2, a)].sum(),
        max(w[i] + w[j] for i, j in combinations(range(16, 128), 2) if j - i >= 9),
    )
print("882 packaged forecasts and 28,224 assignment checks passed")
