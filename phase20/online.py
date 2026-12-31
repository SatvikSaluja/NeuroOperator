"""Phase 20H. Measured rolling support and retrospective fixed-triple controls."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from decoder import (
    split,
    out,
    SEEDS,
    JOBS,
    heads,
    stats,
    spikes,
    guard,
    ci,
    readlib,
    write,
    t,
    features,
    window_decode,
    decode,
    hybrid,
    TOLS,
)
from test19 import active


def representations(a, y, q, pre):
    b = pre.mean()
    count = np.array([len(spikes(u)) for u in y])
    first = [spikes(u)[0] if k else 128 for u, k in zip(y, count)]
    rest = y[:, :15].mean(1)
    # Most recent in case of a tie
    j = 2 - np.argmin(abs(a[::-1] - q))
    basic = [q, b, pre.std()]
    high = a[count == 0].max(initial=0)
    low = a[count > 0].min(initial=1.5)
    summary = [
        (count > 0).mean(),
        high,
        low,
        q - high,
        q - low,
        count[j],
        a[j],
        q - a[j],
    ]
    r = np.argsort(a)
    extra = [np.interp(q, a[r], values[r]) for values in [count, np.array(first), rest]]
    short = np.r_[basic, a, q - a, rest, y.max(1) - rest, count, first]
    return dict(
        basic=short,
        full=np.r_[short, summary, extra],
        recent=basic + [count[-1], a[-1]],
        threshold=basic + summary,
        ranked=basic + summary,
        nearest=y[j] - rest[j] + b,
        x=features(a, y, q, b)[0],
        b=b,
    )


def dataset(lib, scope, mode):
    clocks = pd.read_csv(
        out / ("clock.csv" if scope == "replicate" else "mouse_clock.csv")
    ).rename(columns={"subject": "donor"})
    rows = []
    X = []
    Y = []
    ad = []
    for r, z in lib:
        guard()
        c = clocks[clocks.donor == r["donor"]].sort_values("index")
        assert set(c.sweep) == set(r["order"]) and len(c) == len(r["order"])
        assert (np.diff(c.start) >= 0).all()
        if scope != "train":
            assert (np.diff(c.start) > 0).all()
        order = [r["order"].index(s) for s in c.sweep]
        for rank, j in enumerate(order):
            if mode == "rolling":
                if rank < 3:
                    continue
                fit = order[rank - 3 : rank]
            else:
                if j < len(order) - 2:
                    continue
                fit = sorted(range(3), key=order.index)
            assert j not in fit and len(set(fit)) == 3
            a = z["a"][fit]
            y = z["y"][fit, :128]
            q = z["a"][j]
            pre = z["y"][j, :15]
            x = representations(a, y, q, pre)
            x["ranked"].append(rank)
            X.append(x)
            if scope != "train":
                ad.append((a, y, q))
            rows.append(
                dict(
                    scope=scope,
                    mode=mode,
                    donor=r["donor"],
                    sweep=r["order"][j],
                    fit=" ".join(r["order"][k] for k in fit),
                    later=sum(order.index(k) > rank for k in fit),
                    rank=rank,
                )
            )
            Y.append(z["y"][j, :128])
    return (
        pd.DataFrame(rows),
        {k: np.stack([x[k] for x in X]) for k in X[0]},
        np.stack(Y),
        ad,
    )


def fit():
    lib = split()
    meta, x, y, _ = dataset(lib["train"], "train", "rolling")
    w = 1 / meta.groupby("donor").donor.transform("size")
    w = np.array(w / w.mean())
    e = np.zeros_like(y)
    for u, v in zip(y, e):
        v[spikes(u)] = 1
    k = e.sum(1)
    target = np.column_stack([2 * (k > 0), 2 * k, e, (y - x["b"][:, None]) / 20])
    runs = []
    for name, group in [
        ("evaluation", lib["evaluation"]),
        ("replicate", readlib("replicate")),
    ]:
        for mode in ["rolling", "fixed"]:
            frame, Z, Y, cal = dataset(group, name, mode)
            runs.append([frame, Z, Y, cal, {}])
    for method in ["recent", "threshold", "ranked"]:
        scale = StandardScaler().fit(x[method])
        model = LogisticRegression(max_iter=500).fit(scale.transform(x[method]), k > 0)
        assert model.n_iter_[0] < 500
        for _, z, _, _, pred in runs:
            pred[method] = model.predict_proba(scale.transform(z[method]))[:, 1]
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for array in [
        target,
        w,
        x["basic"],
        x["full"],
        *(z["full"] for _, z, _, _, _ in runs),
    ]:
        digest.update(array.tobytes())
    for method in ["basic", "full"]:
        for seed in SEEDS:
            dest = cache / f"{digest.hexdigest()[:16]}-{method}-{seed}.npz"
            key = method + str(seed)
            if dest.exists():
                with np.load(dest) as f:
                    for j, (_, _, _, _, pred) in enumerate(runs):
                        pred[key] = f[f"arr_{j}"]
                continue
            guard()
            learner = ExtraTreesRegressor(
                n_estimators=64,
                min_samples_leaf=6,
                max_features=0.8,
                random_state=seed,
                n_jobs=1,
            )
            learner.fit(x[method], target, sample_weight=w)
            for _, z, _, _, pred in runs:
                pred[method + str(seed)] = learner.predict(z[method])
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, *(run[-1][key] for run in runs))
            tmp.replace(dest)
        for _, _, _, _, pred in runs:
            pred[method] = np.mean([pred[method + str(seed)] for seed in SEEDS], axis=0)
    return runs


def evaluate(meta, z, y, cal, pred):
    b = z["b"][:, None]
    x = t.Tensor(z["x"])
    net = heads(JOBS[5], x, b)
    mse = heads(JOBS[0], x, b)
    rows = []
    for j, (a, u, q) in enumerate(cal):
        if j % 25 == 0:
            guard()

        def add(name, p=None, v=None, ev=None):
            obs = y[j]
            n = len(spikes(obs))
            scores = dict(**meta.iloc[j].to_dict(), method=name, truth=n)
            if p is not None:
                scores.update(prob=p, brier=(p - int(n > 0)) ** 2)
            if v is not None:
                scores.update(stats(obs, v))
                scores.update(
                    {
                        "event_" + k: val
                        for k, val in stats(obs, v, ev).items()
                        if k.startswith(("f", "match"))
                        or k in ["events", "pred", "count_mae"]
                    }
                )
            rows.append(scores)

        add("RC", v=z["x"][j, :, 3] * 20 + b[j])
        add("nearest", v=z["nearest"][j])
        for m in ["recent", "threshold", "ranked"]:
            add(m, p=pred[m][j])
        ad = None
        for seed in ["mean", *map(str, SEEDS)]:
            v, p, c, d, _ = [val[j] for val in net[seed]]
            ev = decode(p, c, d)
            tag = "" if seed == "mean" else seed
            baseline = mse[seed][0][j]
            add("split" + tag, p, baseline, ev)
            if seed == "mean":
                add("multi", p, v, ev)
                if len(ev) and not any(len(spikes(tr)) for tr in u):
                    ad = active(a, u, np.array([q]), b[j], 128)[0]["adex_128"][0]
                add("hybrid", p, hybrid(v, ev, q, a, u, ad) if len(ev) else v)
            for method in ["basic", "full"]:
                result = pred[method + tag][j]
                prob, cnt = result[:2] / 2
                times = window_decode(
                    max(1, round(cnt)) if prob >= 0.5 else 0, result[2:130]
                )
                forecast = result[130:] * 20 + b[j]
                add(method + tag, prob, forecast, times)
                if method == "full":
                    add("blend" + tag, prob, (forecast + baseline) / 2, times)
    return rows


def report(df):
    summaries = []
    pairs = []
    for (scope, mode), run in df.groupby(["scope", "mode"]):
        score = {}
        for method, g in run.groupby("method"):
            h = g.groupby("donor").mean(numeric_only=True)
            score[method] = h
            r = dict(scope=scope, mode=mode, method=method, n=len(g), donors=len(h))
            for col in [
                "rmse",
                "rel",
                "brier",
                "event_count_mae",
                "pred",
                "event_pred",
            ]:
                if h[col].notna().any():
                    r[col] = h[col].mean()
            if h.rmse.notna().any():
                for prefix in ["", "event_"]:
                    for tau in TOLS:
                        key = prefix + "f" + str(tau)
                        r[key] = h[key].mean()
                        r[prefix + "pooled" + str(tau)] = (
                            2
                            * g[prefix + "match" + str(tau)].sum()
                            / (g.truth + g[prefix + "pred"]).sum()
                        )
            summaries.append(r)
        ref = score["split"]
        idx = np.random.default_rng(19001).integers(len(ref), size=(10000, len(ref)))

        def pooled(h, ix):
            return (
                2
                * h.event_match2.values[ix].sum(axis=-1)
                / (h.truth + h.event_pred).values[ix].sum(axis=-1)
            )

        sizes = run[run.method == "split"].groupby("donor").size()
        for name, h in score.items():
            if name == "split":
                continue
            assert h.index.equals(ref.index)
            for key in ["brier", "rmse", "rel", "event_pooled2"]:
                if key == "event_pooled2":
                    if h.rmse.isna().all():
                        continue
                    # Resample donor blocks with the same multiplicity for both sides.
                    v = h.mul(sizes, axis=0)
                    base = ref.mul(sizes, axis=0)
                    dif = pooled(v, idx) - pooled(base, idx)
                    d = pooled(v, slice(None)) - pooled(base, slice(None))
                    lo, hi = np.nanquantile(dif, [0.025, 0.975])
                else:
                    if h[key].isna().all():
                        continue
                    d = (h[key] - ref[key]).mean()
                    lo, hi = ci(h[key] - ref[key])
                pairs.append(
                    dict(
                        scope=scope,
                        mode=mode,
                        method=name,
                        reference="split",
                        metric=key,
                        delta=d,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(out / "online.csv", summaries)
    write(out / "online_pairs.csv", pairs)


if __name__ == "__main__":
    rows = []
    for run in fit():
        rows.extend(evaluate(*run))
    write(out / "online_trials.csv", rows)
    report(pd.DataFrame(rows))
