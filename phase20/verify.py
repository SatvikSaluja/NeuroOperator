from pathlib import Path
import numpy as np, pandas as pd

p = Path("phase20")


def load(k):
    return pd.read_csv(p / (k + ".csv"), dtype={"donor": str}, low_memory=False)


a = load("insertion")
for scope, n in [("evaluation", 38), ("replicate", 23)]:
    g = load(scope).astype({"donor": str})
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


# Rebuild all displayed mean errors from trials, independently of the inference code.
def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-7, equal_nan=True)


for tag in ["decoder", "online"]:
    raw = load(tag + "_trials")
    summaries = load(tag)
    keys = [
        "scope",
        "mode" if tag == "online" else "seed",
        "method" if tag == "online" else "model",
    ]
    assert not raw.duplicated(keys + ["donor", "sweep"]).any()
    summary = summaries.set_index(keys)
    for key, g in raw.groupby(keys):
        row = summary.loc[key]
        by = g.groupby("donor").mean(numeric_only=True)
        if g.rmse.notna().any():
            assert g.rmse.notna().all()
            close(g.rmse**2, g.mse)
            close(by.rmse.mean(), row.rmse)
            close(by.rel.mean(), row.rel)
            if tag == "online":
                close(
                    2 * g.event_match2.sum() / (g.truth + g.event_pred).sum(),
                    row.event_pooled2,
                )
        if tag == "online" and g.prob.notna().any():
            close((g.prob - (g.truth > 0).astype(int)) ** 2, g.brier)
            close(by.brier.mean(), row.brier)
        if tag == "decoder" and key[2] == "greedy" and key[1] == "mean":
            old = load(key[0]).query("method=='hybrid'")
            close(g.rmse, old.rmse)
            close(g.f2, old.f2)

# Use actual acquisition times to independently verify rolling triplets.
for scope, file in [("evaluation", "mouse_clock"), ("replicate", "clock")]:
    clock = load(file).rename(columns={"subject": "donor"}).astype({"donor": str})
    if scope == "evaluation":
        clock = clock[clock.role == "evaluation"]
    rolling = raw[(raw.scope == scope) & (raw["mode"] == "rolling")]
    for donor, z in clock.groupby("donor"):
        t = z.sort_values("start")
        assert t.start.is_unique and t["index"].is_monotonic_increasing
        order = list(t.sweep)
        rows = rolling[rolling.donor == donor]
        assert set(rows.sweep) == set(order[3:])
        assert rows.groupby("method").size().eq(len(order) - 3).all()
        for fit, query in rows[["fit", "sweep"]].drop_duplicates().values:
            j = order.index(query)
            assert fit.split() == order[j - 3 : j]
    assert rolling.later.eq(0).all()
    assert rolling.donor.nunique() == clock.donor.nunique()

d = load("memory_trials")
for r in load("memory").itertuples():
    g = d[d.scope == r.scope]
    loss = (g[r.method] - g.active) ** 2
    close(loss.groupby(g.donor).mean().mean(), r.equal_brier)
    close(loss.mean(), r.brier)
assert load("interior").f1.eq(1).all()
print(
    "Decoder replay, acquisition times, past-only triples, memory and online scores verified"
)

cross = load("cross_trials")
assert not cross.duplicated(["mode", "donor", "sweep", "seed", "policy"]).any()
assert cross.groupby(["mode", "donor", "sweep", "seed"]).size().eq(8).all()
g = load("cross")
for r in g[(g.seed == "mean") & (g.part == "all")].itertuples():
    m = cross[
        (cross.scope == r.scope)
        & (cross["mode"] == r.mode)
        & (cross.seed == r.seed)
        & (cross.policy == r.policy)
    ]
    close(r.pooled2, 2 * m.tp2.sum() / (m.n.sum() + m.k.sum()))
    if r.policy in ["NNG", "FFW"]:
        method = "split" if r.policy == "NNG" else "full"
        close(r.pooled2, summary.loc[(r.scope, r.mode, method), "event_pooled2"])
print("All eight combinations present, ensemble scores and online endpoints verified")
