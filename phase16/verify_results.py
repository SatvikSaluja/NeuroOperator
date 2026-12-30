"""Read-only verification of published tables without simulator, models or cache.
Run python3 phase16/verify_results.py with NumPy and pandas installed.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent


def read(stem):
    return pd.read_csv(root / f"{stem}.csv", float_precision="round_trip")


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-11, equal_nan=True)


def interval(d):
    a = np.array(d, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return (np.nan, np.nan, np.nan)
    draws = np.random.default_rng(161).integers(len(a), size=(5000, len(a)))
    return [np.mean(a), *np.percentile(np.mean(a[draws], axis=1), [2.5, 97.5])]


def feedback():
    f = read("feedback")
    assert len(f) == 4608 and not f.duplicated(["method", "count", "i"]).any()
    assert set(f.i) == set(range(128))
    for n, g in f.groupby("count"):
        assert g.ids.map(
            lambda text: len(set(text.split())) == n + 1 and text.split()[0] == "0"
        ).all()
    for arm in ["fixed", "frozen"]:
        comparisons = read("feedback_vs_" + arm)
        assert len(comparisons) == 256
        tables = {}
        for r in comparisons.itertuples():
            key = r.count, r.metric
            if key not in tables:
                tables[key] = f[f["count"] == r.count].pivot(
                    index="i", columns="method", values=r.metric
                )
            a = tables[key]
            d = (a[r.comparator] - a[arm]).dropna()
            assert len(d) == r.n
            close(interval(d), [r.difference, r.lo, r.hi])
    print("HH feedback: 4,608 paths and 512 paired rows")


def reserve():
    a = read("reserve")
    assert len(a) == 512
    for r in a.itertuples():
        costs = {"update": 0.25, "measure": 1, "refresh": 0.5, "verify": 0.25}
        events = r.actions.split()
        assert r.cost == sum(costs[q] for q in events) <= 4
        tail = events[::-1].index("update") if "update" in events else len(events)
        assert r.tail == sum(costs[q] for q in events[::-1][:tail])
    ref = read("reserve_diff")
    assert len(ref) == 27
    for r in ref.itertuples():
        g = a.pivot(index="i", columns="arm", values=r.metric)
        d = (g.reserve - g[r.ref]).dropna()
        close(interval(d), [r.delta, r.lo, r.hi])
        assert [sum(d < 0), sum(d > 0), sum(d == 0)] == [r.lower, r.higher, r.ties]
    print("Budget replay: 512 action ledgers and 27 paired rows")


def donors():
    pool = json.loads((root / "sources.json").read_text())
    eligible = {r["donor"]: r["order"] for r in pool if r["eligible"]}
    assert len(set(r["donor"] for r in pool)) == len(pool) == 64
    m = read("mouse")
    assert set(m.i) == set(eligible) and len(m) == 63 * 2 * 9 * 4
    for r in m.itertuples():
        order = eligible[r.i]
        assert set(r.selected.split()) <= set(order[:-2]) and r.protocol in order[-2:]
    tests = read("mouse_diff")
    assert len(tests) == 288
    for r in tests.itertuples():
        z = m[m.model == r.model]
        if r.group != "all":
            z = z[z.spike == int(r.group == "spiking")]
        g = z.groupby(["i", "arm"])[r.metric].mean().unstack()
        d = (g[r.policy] - g[r.baseline]).dropna()
        assert len(d) == r.defined
        close(interval(d), [r.delta, r.lo, r.hi])
    print("Mouse: 63 eligible donors, disjoint sweeps and 288 paired rows")


def certificates():
    for name in ["hh", "heat", "lv", "hnn"]:
        if name == "hnn" and not (root / "cert_diff-hnn.csv").exists():
            continue
        f = read("cert_profiles-" + name)
        assert len(f) == 3072 and not f.duplicated(["i", "method", "budget"]).any()
        assert (f.violation == (f.regret > f.certificate + 1e-9)).all()
        assert not (f.covered.astype(bool) & f.violation.astype(bool)).any()
        for r in read("cert_diff-" + name).itertuples():
            a = f[(f.split == r.split) & (f.budget == r.budget)].pivot(
                index="i", columns="method", values=r.metric
            )
            close(interval(a[r.method] - a[r.reference]), [r.delta, r.lo, r.hi])
        print(name, "certificate rows and paired intervals verified")


def dynamics():
    for name in ["continuous", "band"]:
        if name == "band" and not (root / "band_diff.csv").exists():
            continue
        f = pd.concat([pd.read_csv(p) for p in sorted(root.glob(name + "-*-*.csv"))])
        keys = ["mode", "dt", "H"]
        assert not f.duplicated(keys + ["i", "seed"]).any()
        assert f.groupby(keys).size().eq(12).all()
        tab = read(name).set_index(keys).sort_index()
        close(f.groupby(keys)[list(tab.columns)].mean(), tab)
        if name == "band":
            checks = read("band_diff")
            assert len(checks) == 144
            for r in checks.itertuples():
                a = (
                    f[(f.dt == r.dt) & (f.H == r.H)]
                    .groupby(["i", "mode"])[r.metric]
                    .mean()
                    .unstack()
                )
                close(interval(a[r.arm] - a.mixed), [r.delta, r.lo, r.hi])
            g = f[f["mode"].isin(["scaled", "mixed"])]
            assert g.variation.max() < 0.01 and (g.rmse + 0.01 >= g.floor).all()
        print(name, len(f), "seed and profile rows checked")
    if (root / "masked_diff.csv").exists():
        f = read("masked")
        assert len(f) == 1664
        loss = f[["loss0", "loss1", "loss2", "loss3"]].to_numpy()
        assert np.array_equal(
            f.chosen, np.where(f.method == "ridge", 0, loss.argmin(1))
        )
        for r in read("masked_diff").itertuples():
            g = f[(f.k == r.k) & (f.seed == r.seed) & (f.noise == r.noise)]
            assert g.i.nunique() == 32
            if r.metric == "fraction":
                t = g.groupby("method")[["num", "den"]].sum()
                q = t.num / t.den
                close([q.ridge, q.broyden], [r.ridge, r.broyden])
            else:
                t = g.pivot(index="i", columns="method", values=r.metric)
                close(interval(t.broyden - t.ridge), [r.delta, r.lo, r.hi])
        print("Masked factorial: estimates and candidate choices checked")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are enabled")
    feedback()
    reserve()
    donors()
    certificates()
    dynamics()
    if (root / "closed_diff.csv").exists():
        f = read("closed")
        assert len(f) == 2304 and set(f.i) == set(range(192, 320))
        assert f.groupby(["i", "arm"]).ids.nunique().eq(1).all()
        for r in read("closed_diff").itertuples():
            if r.context == "selection":
                g = f[f.method == "best"].pivot(
                    index="i", columns="arm", values=r.metric
                )
            else:
                g = f[f.arm == r.context].pivot(
                    index="i", columns="method", values=r.metric
                )
            close(interval(g[r.policy] - g[r.baseline]), [r.delta, r.lo, r.hi])
        print("HNN nonlinear feedback contrasts verified")
    else:
        print("Pending: no complete HNN nonlinear feedback table")
