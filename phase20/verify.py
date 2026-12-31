from pathlib import Path
import numpy as np, pandas as pd

p = Path("phase20")


def load(k):
    return pd.read_csv(p / (k + ".csv"))


a = load("insertion")
for scope, n in [("evaluation", 38), ("replicate", 23)]:
    g = load(scope).astype({"donor":str})
    w = g[g.method.isin(["hybrid", "voltage"])].pivot(
        index=["donor", "sweep"], columns="method", values="mse"
    )
    d = w.hybrid - w.voltage
    assert (d > 0).sum() == n and d.min() == 0
    h = a[a.scope == scope].set_index(["donor", "sweep"]).reindex(d.index)
    np.testing.assert_allclose(d, h.power - h.gain, atol=1e-4)
assert (a.group == "equal").sum() == 24
g = load("native")
for ms, u in g.groupby("ms"):
    d = u.groupby("donor").delta.mean().values
    assert len(d) == 17
    row = load("native_summary").set_index("ms").loc[ms]
    q = np.random.default_rng(19001).choice(d, (10000, 17)).mean(1)
    np.testing.assert_allclose(
        [row.delta, row.lo, row.hi], [d.mean(), *np.percentile(q, [2.5, 97.5])]
    )
for (scope, m), g in load("prob_raw").groupby(["scope", "model"]):
    a = load("prob").query("scope==@scope and model==@m").iloc[0]
    np.testing.assert_allclose(
        ((g.prob - (g.observed > 0).astype(float)) ** 2).mean(), a.brier
    )
assert len(load("draws")) == 613 * 6
assert load("metadata").subject.nunique() == 84
print(
    "Rendering counts and identity, native bootstrap, probability scores and panel sizes verified"
)
