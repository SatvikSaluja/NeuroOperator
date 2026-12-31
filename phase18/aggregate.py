"""Collect comparison counts and mechanism diagnostics from saved scores."""

from pathlib import Path
import pandas as pd
import numpy as np

p = Path("phase18")


def read(name):
    return pd.read_csv(p / (name + ".csv"))


local = read("hnn_local")
ref = local[(local.dt == 0.025) & (local.step == 0.001)]
a = read("long_local")
a["active"] = a.rms >= 1e-6
a["concentrated"] = a.sd / (0.15 / np.sqrt(3)) <= 0.5
a["kca"] = a.name.str.contains("KCa")
a["compartment"] = a.name.str.split("_").str[0]
a.groupby(["ms", "kca"]).agg(
    n=("name", "size"),
    active=("active", "sum"),
    concentrated=("concentrated", "sum"),
    noise_limited=("noise_limited", "sum"),
    mean_rank=("rank", "mean"),
    median_rms=("rms", "median"),
).to_csv(p / "local_counts.csv")
h = read("hnn_range")
h["above"] = h.rms >= h.sigma
h.groupby("ms").agg(
    n=("name", "size"),
    above=("above", "sum"),
    median=("rms", "median"),
    max=("rms", "max"),
    nonlinear=("nonlinear_rmse", "max"),
).to_csv(p / "range_summary.csv")
m = read("late")
m.groupby(["fit", "start", "end", "model", "donor"])[
    ["rmse", "rel", "f0.5", "f1", "f2", "f5", "count_mae"]
].mean().groupby(level=[0, 1, 2, 3]).mean().to_csv(p / "late_summary.csv")
g = read("neural_shift_scores")
info = pd.DataFrame(__import__("json").load(open(p / "shift_sources.json")))[
    ["donor", "stratum"]
]
g = g.merge(info, validate="m:1")
a = read("overlay_shift_scores").merge(info, validate="m:1")
g = pd.concat([g, a])
cols = ["rmse", "rel", "f0.5", "f1", "f2", "f5", "count_mae"]


def summary(a):
    b = a.groupby("donor")[cols].mean()
    positive = a.spike > 0
    pred = a.pred > 0
    n = positive.sum() + pred.sum()
    return dict(
        donors=len(b),
        sweeps=len(a),
        **b.mean().to_dict(),
        occurrence=2 * (positive & pred).sum() / n if n else np.nan,
    )


pd.DataFrame(
    [
        dict(stratum=l, model=m, **summary(z))
        for (l, m), z in g.groupby(["stratum", "model"])
    ]
).to_csv(p / "shift_by_type.csv", index=False)
z = read("shift_risk").merge(info, validate="m:1")
q = __import__("json").load(open(p / "calibration.json"))
pd.DataFrame(
    [
        dict(
            stratum=k,
            method=m,
            n=b.donor.nunique(),
            donor=(b.groupby("donor")["score_" + m].max() <= q[m]).mean(),
            width=2 * q[m] * b["scale_" + m].mean(),
        )
        for k, b in z.groupby("stratum")
        for m in q
    ]
).to_csv(p / "coverage_by_type.csv", index=False)
rows = []
for path in sorted(p.glob("*_summary.csv")):
    v = pd.read_csv(path)
    if "diff" not in v:
        continue
    dif = v[(v.model != "fitted") & v["diff"].notna()]
    rows.append(
        dict(
            source=path.name,
            comparator="fitted RC",
            contrasts=len(dif),
            all_sweeps=(dif.group == "all").sum(),
        )
    )
for comp in ["random", "fixed"]:
    a = read("acquisition_summary")
    n = (a.policy != comp).sum()
    rows.append(
        dict(
            source="acquisition_summary.csv", comparator=comp, contrasts=n, all_sweeps=n
        )
    )
for name, k in [("phase16", 1), ("historical", 2), ("shift", 2), ("fresh", 1)]:
    f = read("paired_" + name)
    if k > 1:
        rows.append(
            dict(
                source="paired_" + name + ".csv",
                comparator="fitted RC by stratum",
                contrasts=len(f),
                all_sweeps=len(f),
            )
        )
pd.DataFrame(rows).to_csv(p / "comparisons.csv", index=False)
