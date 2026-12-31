"""Offline score verification from committed rows with optional cached arrays."""

import hashlib, json, sys, csv
from pathlib import Path
import numpy as np
import pandas as pd

p = Path("phase18")


def read(k):
    return pd.read_csv(p / (k + ".csv"))


old = read("donor_manifest")
assert old.donor.is_unique and old.cell.is_unique
seen = set(old.donor)
specimens = set(old.cell)
order = {r.donor: r.order.split() for r in old.itertuples() if r.eligible}
assert len(order) == 75
report = []
groups = ["fresh", "historical"]
if (p / "shift_sources.json").exists():
    groups.append("shift")
for group in groups:
    data = json.load(open(p / (group + "_sources.json")))
    for r in data:
        d = r["donor"]
        i = r["cell"]
        assert d not in seen and i not in specimens
        seen.add(d)
        specimens.add(i)
        seq = r["order"]
        assert len(seq) == len(set(seq))
        assert seq == sorted(
            seq, key=lambda k: hashlib.sha256(f"{i}:{k}".encode()).digest()
        )
        assert r["eligible"] == (len(seq) >= 7)
        if r["eligible"]:
            order[d] = seq
    all_scores = read("neural_" + group + "_scores")
    expected = {(r["donor"], s) for r in data if r["eligible"] for s in r["order"][-2:]}
    assert all_scores.model.nunique() == 36
    for _, a in all_scores.groupby("model"):
        assert set(zip(a.donor, a.sweep)) == expected and len(a) == len(expected)
    assert np.isfinite(all_scores[["rmse", "rel"]]).all().all()
    s = all_scores.query("model=='gated'")
    if group == "fresh":
        assert len(s) == 194 and s.donor.nunique() == 97
        control = (
            read("neural_fresh_summary")
            .query("model=='gated' and group=='all'")
            .iloc[0]
        )
        pivot = all_scores.pivot(
            index=["donor", "sweep"], columns="model", values="rmse"
        )
        paired = (pivot.gated - pivot.fitted).groupby("donor").mean()
        idx = np.random.default_rng(18001).integers(
            len(paired), size=(10000, len(paired))
        )
        ci = np.quantile(paired.values[idx].mean(1), [0.025, 0.975])
        np.testing.assert_allclose(
            [control["diff"], control.lo, control.hi], [paired.mean(), *ci], atol=1e-10
        )
        assert s.pred.sum() == 0 and s.spike.sum() == 81
        if "--cache" in sys.argv:
            for r in data:
                if not r["eligible"]:
                    continue
                with (
                    np.load(p / "cache" / f"cell{r['cell']}.npz") as z,
                    np.load(p / "cache" / f"neural{r['donor']}.npz") as preds,
                ):
                    y = z["y"][-2:, :128]
                    mean = sum(preds[f"gated{k}"] for k in (181, 182, 183)) / 3
                    np.testing.assert_allclose(preds["gated"], mean)
                    # Independently refit the single exponential, using scalar inner products.
                    base = z["y"][:, :15].mean(1)
                    x = z["a"][:3]
                    v = z["y"][:3, :128] - base[:3, None]
                    best = np.inf
                    for tau in (5, 10, 15, 20, 30, 50):
                        shape = 1 - np.exp(
                            -0.5 * np.maximum(0, np.arange(128) - 15) / tau
                        )
                        design = np.outer(x, shape)
                        R = max(0, np.vdot(design, v) / np.vdot(design, design))
                        loss = np.linalg.norm(v - design * R)
                        if loss < best:
                            best = loss
                            ref = base[-2:, None] + np.outer(z["a"][-2:], R * shape)
                    np.testing.assert_allclose(preds["fitted"], ref, atol=1e-9)
                    for name, estimate in [("gated", mean), ("fitted", ref)]:
                        valid = (
                            all_scores[
                                (all_scores.donor == r["donor"])
                                & (all_scores.model == name)
                            ]
                            .set_index("sweep")
                            .loc[r["order"][-2:]]
                        )
                        np.testing.assert_allclose(
                            valid.rmse,
                            np.linalg.norm(estimate - y, axis=1) / np.sqrt(128),
                            atol=1e-9,
                        )
                        np.testing.assert_allclose(
                            valid.rel,
                            np.std(estimate - y, axis=1) / np.std(y, axis=1),
                            atol=1e-9,
                        )
    print(
        group,
        len(expected) // 2,
        "donors",
        len(expected),
        "held-out sweeps, disjoint IDs",
    )
for z in read("acquisition").itertuples():
    ids = z.selected.split()
    assert len(ids) == len(set(ids)) == z.extra + 1
    assert set(ids).issubset(order[z.donor][:-2]) and z.sweep in order[z.donor][-2:]
print("Acquisition split, primary interval and model completeness passed")
if "--cache" in sys.argv:
    print("Reconstructed all 194 control trajectories and gated scores")

# Independent checks for new and historical recordings and native event timing.
register = read("cohorts")
assert set(register.donor) == seen and set(register.cell) == specimens
assert len(register) == 266 and register.eligible.sum() == 259
assert register.sha256.str.fullmatch("[0-9a-f]{64}").all()
assert register.sha256.is_unique
q = read("enrollment")
assert q.sweeps.sum() == 6269 and q.included.sum() == 4554
native = read("native_events")
assert not native.duplicated(["donor", "sweep"]).any()
for cohort in groups:
    a = native[native.cohort == cohort]
    required = {
        (d, s)
        for d in register.query("cohort==@cohort and eligible").donor
        for s in order[d][-2:]
    }
    assert set(zip(a.donor, a.sweep)) == required
    for rec in a.itertuples():
        for label, k in [("native", "times"), ("sampled", "binned")]:
            times = np.array(json.loads(getattr(rec, k)))
            assert len(times) == getattr(rec, label)
            assert ((0 < times) & (times <= 63.5)).all() and (np.diff(times) > 0).all()
    scores = read("neural_" + cohort + "_scores").query("model=='gated'")
    both = a.merge(scores, on=["donor", "sweep"], validate="1:1")
    assert (both["count"] == both.sampled).all()
    if cohort == "fresh":
        assert (both.native > 0).sum() == 82
        assert ((both.native > 0) & (both.pred == 0)).sum() == 82
print(
    "Verified specimen, donor and file uniqueness, all scoring windows and native crossing counts"
)
