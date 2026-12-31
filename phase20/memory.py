"""Does recent output help more than a description of the cell's past responses?"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from oracle import out, readlib, guard, split, SEEDS, spikes, ci, write, P, old, measure
from prob import LogisticRegression, StandardScaler, metrics


def observe(q, b, sd, a, n, random):
    # All prior queries are observed. Rank is the number of previous eligible steps.
    k = len(a)
    basic = [q, b, sd]
    rank = basic + [k]
    count = n[-1] if k else 0
    amp = a[-1] if k else 0
    candidates = dict(
        basic=basic,
        rank=rank,
        amp=rank + [amp],
        count=rank + [count],
        previous=rank + [count, amp],
        no_rank=basic + [count, amp],
    )
    history = rank + [int(k > 0)]

    def pair(j):
        return [n[j], a[j]] if k >= abs(j) else [0, 0]

    for s in SEEDS:
        candidates["random" + str(s)] = history + pair(
            -random[s].integers(1, k + 1) if k else -1
        )
    candidates["lag2"] = history + pair(-2) + [int(k >= 2)]
    near = pair(int(np.argmin(abs(np.asarray(a) - q)))) if k else [0, 0]
    candidates["nearest"] = history + near
    rates = [v for v, w in zip(a, n) if not w]
    positive = [v for v, w in zip(a, n) if w]
    hi = max(rates, default=0)
    lo = min(positive, default=0)
    candidates["summary"] = (
        history
        + near
        + [
            len(positive) / max(k, 1),
            hi,
            lo,
            q - hi if rates else 0,
            q - lo if positive else 0,
            q - near[1] if k else 0,
        ]
    )
    return candidates


def sequence(lib, scope):
    rng = {s: np.random.default_rng(s) for s in SEEDS}
    rows = []
    features = []
    clocks = pd.read_csv(out / "clock.csv")
    for r, z in lib:
        guard()
        a = []
        counts = []
        if scope == "replicate":
            u = clocks[clocks.subject == r["donor"]].sort_values("index")
            assert (np.diff(u.start) > 0).all() and set(u.sweep) == set(r["order"])
            order = [r["order"].index(s) for s in u.sweep]
        else:
            order = sorted(
                range(len(z["a"])), key=lambda j: int(r["order"][j].split("_")[-1])
            )
        for i in order:
            q = float(z["a"][i])
            y = z["y"][i, :128]
            features.append(observe(q, y[:15].mean(), y[:15].std(), a, counts, rng))
            n = len(spikes(y))
            rows.append(
                dict(
                    scope=scope,
                    donor=r["donor"],
                    sweep=r["order"][i],
                    rank=len(a),
                    active=int(n > 0),
                )
            )
            a.append(q)
            counts.append(n)
    return pd.DataFrame(rows), {
        m: np.array([v[m] for v in features]) for m in features[0]
    }


def run():
    lib = split()
    tr, x = sequence(lib["train"], "train")
    tests = {
        s: sequence(v, s)
        for s, v in [
            ("evaluation", lib["evaluation"]),
            ("replicate", readlib("replicate")),
        ]
    }
    for m, a in x.items():
        scale = StandardScaler().fit(a)
        model = LogisticRegression(max_iter=500).fit(scale.transform(a), tr.active)
        assert model.n_iter_.max() < 500
        for meta, z in tests.values():
            meta[m] = model.predict_proba(scale.transform(z[m]))[:, 1]
    summary = []
    pairs = []
    for s, (r, z) in tests.items():
        r["random"] = r[["random" + str(i) for i in SEEDS]].mean(axis=1)
        losses = {}
        for m in [*x, "random"]:
            p = r[m].clip(1e-10, 1 - 1e-10)
            y = r.active
            vals = (
                pd.DataFrame(
                    dict(
                        brier=(p - y) ** 2,
                        logloss=-y * np.log(p) - (1 - y) * np.log1p(-p),
                    )
                )
                .groupby(r.donor)
                .mean()
            )
            losses[m] = vals
            scores = metrics(y.to_numpy(), p.to_numpy())
            summary.append(
                dict(
                    scope=s,
                    method=m,
                    donors=len(vals),
                    equal_brier=vals.brier.mean(),
                    equal_nll=vals.logloss.mean(),
                    **scores,
                )
            )
        for m in losses:
            for ref in ["basic", "previous"]:
                if m == ref:
                    continue
                d = (losses[m] - losses[ref]).brier
                lo, hi = ci(d)
                pairs.append(
                    dict(
                        scope=s,
                        method=m,
                        reference=ref,
                        n=len(d),
                        delta=d.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.concat([r for r, z in tests.values()]).to_csv(
        out / "memory_trials.csv", index=False
    )
    write(out / "memory.csv", summary)
    write(out / "memory_pairs.csv", pairs)
    return summary


def repeats():
    groups = pd.read_csv(P / "repeat_model.csv").query(
        "mode=='shared' and model=='mse'"
    )
    order = {
        r["cell"]: r["order"]
        for name in ["fresh", "shift"]
        for r in json.loads(Path(f"phase18/{name}_sources.json").read_text())
        if r["eligible"]
    }
    rows = []
    for u in groups.itertuples():
        guard()
        ix = [order[u.cell].index(k) for k in u.test.split()]
        assert (np.diff([int(k.split("_")[1]) for k in u.test.split()]) > 0).all()
        with np.load(old / f"cell{u.cell}.npz") as z:
            Y = z["y"][ix, :128].astype(float)
        for i in range(1, len(Y)):
            for m, alternatives in [
                ("random", Y[:i]),
                ("last", [Y[i - 1]]),
                ("past_mean", [Y[:i].mean(0)]),
            ]:
                v = pd.DataFrame(
                    [
                        dict(**measure(Y[i], p), mse=np.mean((p - Y[i]) ** 2))
                        for p in alternatives
                    ]
                ).mean()
                rows.append(dict(model=m, donor=u.donor, pA=u.pA, **v.to_dict()))
    g = (
        pd.DataFrame(rows)
        .groupby(["model", "donor", "pA"])
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    result = []
    for m in ["random", "last", "past_mean"]:
        d = g.loc[m].mse - g.loc["random"].mse
        lo, hi = ci(d)
        result.append(
            dict(
                method=m,
                donors=len(d),
                queries=len(rows) // 3,
                delta=d.mean(),
                lo=lo,
                hi=hi,
                **g.loc[m].mean().to_dict(),
            )
        )
    write(out / "prior_only.csv", result)


if __name__ == "__main__":
    run()
    repeats()
