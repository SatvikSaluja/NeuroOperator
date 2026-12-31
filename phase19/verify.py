"""Read-only verification independent of scoring and modeling code."""

import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

P = Path("phase19")


def load(n):
    return pd.read_csv(P / (n + ".csv"))


split = load("split")
assert split.donor.is_unique and split.cell.is_unique
assert split.role.value_counts().to_dict() == dict(
    train=96, cal=30, evaluation=46, diverse=21
)
for r in split.query("role in ['evaluation','cal']").itertuples():
    assert len(set(r.fit.split() + r.score.split())) == 5
a = load("runs")
assert (
    len(a) == 57
    and a.job.nunique() == 19
    and a.groupby("job").seed.nunique().min() == 3
)
assert np.isfinite(a.loss).all()
d = load("regions")
b = load("components")
np.testing.assert_allclose(
    d.groupby(["model", "donor", "sweep"]).sse.sum(),
    b.set_index(["model", "donor", "sweep"]).total.sort_index(),
)
assert (d.groupby(["model", "donor", "sweep"]).n.sum() == 128).all()
np.testing.assert_allclose(b.iloc[:, 4:].sum(axis=1), b.total)
g = load("pairs")
r = g[(g["group"] == "phase16") & (g.window == "64") & (g.source == "within")]
assert len(r) == 484 and r.donor.nunique() == 60 and r.f2.count() == 70
np.testing.assert_allclose(r.groupby("donor").f2.mean().mean(), 0.13402777777777777)
a = load("rate_scores")
b = load("alignment")
v = a[a.grid == "sampled"].merge(b, on=["donor", "sweep", "method"], validate="1:1")
assert len(v) == 426
for k in ["occ", "f2", "rmse", "rel"]:
    np.testing.assert_allclose(v[k + "_x"], v[k + "_y"])
for group in ["sampled", "native"]:
    q = a[a.grid == group].pivot(
        index=["donor", "sweep"], columns="method", values="occ"
    )
    assert q.notna().all().all() and q.aligned.min() == q.template.min() == 1
print(
    "Historical pairs, split, loss runs, disjoint error accounting and independent alignment checks passed"
)
allids = set()
for f in ["external", "replication"]:
    for row in json.loads((P / (f + ".json")).read_text()):
        assert row["subject"] not in allids
        allids.add(row["subject"])
for scope in ["evaluation", "replicate", "external"]:
    if scope == "external" and not (P / "external_scores.csv").exists():
        continue
    g = load(scope + "_scores")
    s = load(scope + "_summary")
    if scope == "evaluation":
        expected = {
            (str(r.donor), k)
            for r in split[split.role == scope].itertuples()
            for k in r.score.split()
        }
    else:
        lib = json.loads((P / (scope + "_manifest.json")).read_text())
        assert all(z["role"] == scope for z in lib)
        expected = set()
        for r in lib:
            if not r["eligible"]:
                continue
            order = r["order"]
            assert len(set(order)) == len(order) >= 7
            assert order == sorted(
                order,
                key=lambda k: hashlib.sha256(
                    (r["subject"] + ":" + k).encode()
                ).digest(),
            )
            expected.update((r["subject"], k) for k in order[-2:])
    assert np.isfinite(g[["rmse", "rel", "count_mae"]]).all().all()
    for (m, k), x in g.groupby(["model", "mode"]):
        assert set(zip(x.donor.astype(str), x.sweep)) == expected and len(x) == len(
            expected
        )
        row = s[(s.model == m) & (s["mode"] == k)].iloc[0]
        pos = x["count"] > 0
        pred = x.pred > 0
        if sum(pos) + sum(pred):
            np.testing.assert_allclose(
                row.occurrence, 2 * sum(pos & pred) / (sum(pos) + sum(pred))
            )
        for metric in ["f0.5", "f1", "f2", "f5", "rmse", "rel", "count_mae"]:
            np.testing.assert_allclose(
                row[metric], x.groupby("donor")[metric].mean().mean(), atol=1e-7
            )
    z = (
        g[g["mode"] == "hybrid"]
        .query("model=='multi-96-96-24-300-0'")
        .groupby("donor")
        .rmse.mean()
    )
    y = g[g.model == "fitted"].groupby("donor").rmse.mean()
    row = s.query("model=='multi-96-96-24-300-0' and mode=='hybrid'").iloc[0]
    distribution = (
        np.random.default_rng(19001).choice((z - y).values, (10000, len(z))).mean(1)
    )
    np.testing.assert_allclose(
        np.quantile(distribution, [0.025, 0.975]), [row.lo, row.hi]
    )
    print(scope, len(expected) // 2, "donors", len(s), "model/output rows verified")
# Verify trial dispersion independently using half the pairwise squared difference.
flow = load("repeat_flow")
raw = load("repeat_model")
report = load("repeat_model_summary")
assert flow.donor.is_unique and len(flow) == 103
assert set(flow.donor).isdisjoint(split[split.role != "evaluation"].donor)
assert set(flow.loc[flow.repeats > 0, "donor"]) == set(raw.donor)
assert not raw.duplicated(["donor", "pA", "model", "mode"]).any()
assert (raw.groupby(["donor", "pA"]).size() == 21).all()
shared = raw[raw["mode"] == "shared"]
assert raw.loc[raw["mode"] == "measured", ["S", "E", "W", "B"]].isna().all().all()
np.testing.assert_allclose(shared.D, shared.W + shared.B, atol=1e-9)
np.testing.assert_allclose(shared.S, shared.W * shared.n / (shared.n - 1))
learned = shared[shared.model != "empirical"]
np.testing.assert_allclose(learned.D, learned.E + learned.S, atol=1e-9)
assert shared.loc[shared.model == "empirical", "E"].isna().all()
ref = shared[shared.model == "mse"]
assert len(ref) == 201 and ref.n.sum() == 613 and ref.donor.nunique() == 93
assert ref.mean_cross.sum() == 11
assert not raw.loc[raw.model.str.startswith("mse"), "emitted"].any()
for r in ref.itertuples():
    assert len(set(r.fit.split() + r.test.split())) == 3 + r.n
for r in report[report.subset == "all"].itertuples():
    sel = raw[(raw["mode"] == r.mode) & (raw.model == r.model)]
    h = sel.groupby("donor")[["rmse", "D", "S", "rel", "emitted", "brier", "f2"]].mean()
    for col, v in h.mean().items():
        np.testing.assert_allclose(v, getattr(r, col))
    if r.mode == "shared" and r.model != "empirical":
        np.testing.assert_allclose(h.S.sum() / h.D.sum(), r.variance_ratio)
        idx = np.random.default_rng(19001).choice(len(h), size=(10000, len(h)))
        ratio = h.S.values[idx].sum(1) / h.D.values[idx].sum(1)
        np.testing.assert_allclose(
            np.percentile(ratio, [2.5, 97.5]),
            [r.variance_ratio_lo, r.variance_ratio_hi],
        )
folder = Path("phase18/cache")
if all((folder / f"cell{c}.npz").exists() for c in ref.cell.unique()):
    from itertools import combinations

    orders = {
        z["cell"]: z["order"]
        for name in ["fresh", "shift"]
        for z in json.loads(Path(f"phase18/{name}_sources.json").read_text())
        if z["eligible"]
    }
    for cell, g in ref.groupby("cell"):
        with np.load(folder / f"cell{cell}.npz") as z:
            voltage = z["y"][:, :128].astype(float)
            current = z["a"]
            for r in g.itertuples():
                ix = [orders[cell].index(s) for s in r.test.split()]
                assert min(ix) >= 3 and orders[cell][:3] == r.fit.split()
                assert all(round(1000 * current[j], 1) == r.pA for j in ix)
                u = voltage[ix]
                avg = u.mean(0)
                assert r.mean_cross == int(np.any((avg[1:] >= 0) & (avg[:-1] < 0)))
                s = np.mean([np.mean((v - w) ** 2) / 2 for v, w in combinations(u, 2)])
                np.testing.assert_allclose(s, r.S, atol=1e-9)
    print(
        "19H dispersion and crossings independently reconstructed from all 613 cached sweeps"
    )
else:
    print("19H cache absent, checking committed data only")
print("19H donor exclusions, signed decomposition and bootstrap ratios verified")
print("All checks passed")
