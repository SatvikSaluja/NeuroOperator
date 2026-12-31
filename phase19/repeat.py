from base19 import *
from itertools import combinations
from collections import defaultdict


def pair(x, y):
    a = spikes(x)
    b = spikes(y)
    n = len(a) + len(b)
    err = y - x
    d = dict(
        rmse=np.sqrt(np.mean(err**2)),
        rel=np.std(err) / max(np.std(x), 1e-12),
        count_abs=abs(len(a) - len(b)),
        count_var=(len(a) - len(b)) ** 2 / 2,
        agree=int(bool(len(a)) == bool(len(b))),
        positive=int(len(a) > 0 and len(b) > 0),
        latency=0.5 * abs(a[0] - b[0]) if len(a) * len(b) else np.nan,
        nearest=0.5 * np.mean([min(abs(i - b)) for i in a])
        if len(a) * len(b)
        else np.nan,
        regime="silent"
        if n == 0
        else "discordant"
        if not len(a) * len(b)
        else "single"
        if len(a) == len(b) == 1
        else "train",
        rate=n * 1000 / len(x),
    )
    for tol in [0.5, 1, 2, 5]:
        d["f" + str(tol)] = division(2 * match(a, b, 2 * tol), n)
    return d


def main():
    lib = list(data())
    pool = defaultdict(dict)
    rows = []
    traces = []
    avg = []
    for r, z in lib:
        for i, v in enumerate(z["a"]):
            pool[r["kind"], round(1000 * v, 1)].setdefault(r["donor"], []).append(
                (i, z["y"][i], r["order"][i])
            )
    for (kind, amp), bucket in pool.items():
        ids = sorted(bucket)
        for di, d in enumerate(ids):
            guard()
            obs = bucket[d]
            other = ids[(di + 1) % len(ids)] if len(ids) > 1 else None
            if len(obs) < 2:
                continue
            r = next(x for x, z in lib if x["donor"] == d)
            base = dict(kind=kind, group=r["group"], donor=d, pA=amp)
            for h in H + [None]:
                head = dict(**base, window=h // 2 if h else "full")
                for k, (_, x, s) in enumerate(obs):
                    x = x[:h]
                    a = spikes(x)
                    traces.append(
                        dict(
                            **head,
                            sweep=s,
                            n=len(obs),
                            ms=len(x) / 2,
                            count=len(a),
                            latency=0.5 * (a[0] - 15) if len(a) else np.nan,
                            rest=x[:15].mean(),
                        )
                    )
                    if h in [128, 2016] and len(obs) >= 3:
                        alts = np.stack([v[:h] for _, v, t in obs if s != t])
                        for name, arr in [
                            ("single", alts),
                            ("mean", alts.mean(0, keepdims=True)),
                        ]:
                            counts = np.array([len(spikes(v)) for v in arr])
                            avg.append(
                                dict(
                                    **head,
                                    sweep=s,
                                    method=name,
                                    n=len(alts),
                                    active=int(len(a) > 0),
                                    occurrence=np.mean(counts > 0),
                                    mse=np.mean((arr - x) ** 2),
                                    rmse=np.sqrt(np.mean((arr - x) ** 2, 1)).mean(),
                                    rel=np.std(arr - x, axis=1).mean()
                                    / max(1e-12, x.std()),
                                    correct=np.mean((counts > 0) == bool(len(a))),
                                )
                            )
                for (_, x, s), (_, y, t) in combinations(obs, 2):
                    for tag, dd, v, tid in [("within", d, y, t)] + (
                        [("between", other, bucket[other][0][1], bucket[other][0][2])]
                        if other
                        else []
                    ):
                        n = min(len(x), len(v), h or len(x))
                        u = x[:15].mean()
                        b = v[:15].mean()
                        rows.append(
                            dict(
                                **head,
                                ms=n / 2,
                                first=s,
                                paired=t,
                                second=tid,
                                second_donor=dd,
                                matched=int(other is not None),
                                source=tag,
                                gap="<1"
                                if abs(u - b) < 1
                                else "1-3"
                                if abs(u - b) < 3
                                else ">=3",
                                rest="low"
                                if u + b < -150
                                else "mid"
                                if u + b <= -130
                                else "high",
                                **pair(x[:n], v[:n]),
                            )
                        )
    for name, frame in [("pairs", rows), ("traces", traces), ("averaging", avg)]:
        write(P / f"{name}.csv", frame)
    g = pd.DataFrame(rows)
    g["lat_var"] = 0.5 * g.latency**2
    w = g[g.source == "within"]
    a = w[(w.group == "phase16") & (w.window == 64)]
    assert len(a) == 484 and a.donor.nunique() == 60 and a.f2.count() == 70
    np.testing.assert_allclose(a.groupby("donor").f2.mean().mean(), 0.13402777777777777)
    out = []
    for key in ["kind", "regime", "gap", "rest", "group", "source", "all", "positive"]:
        z = g[g.matched == 1] if key == "source" else w.assign(all="all")
        for (h, label), b in z.groupby(["window", key]):
            cols = [
                "rmse",
                "rel",
                "rate",
                "count_abs",
                "agree",
                "latency",
                "nearest",
                "positive",
                "f0.5",
                "f1",
                "f2",
                "f5",
            ]
            t = b.groupby("donor")[cols + ["count_var", "lat_var"]].mean()
            lo, hi = ci(t.f2)
            out.append(
                dict(
                    by=key,
                    label=label,
                    window=h,
                    pairs=len(b),
                    donors=len(t),
                    defined=b.f2.count(),
                    support=t.f2.count(),
                    **t[cols].mean().to_dict(),
                    count_sd=t.count_var.mean() ** 0.5,
                    latency_sd=t.lat_var.mean() ** 0.5,
                    f2_lo=lo,
                    f2_hi=hi,
                )
            )
    write(P / "repeat_summary.csv", out)
    tr = pd.DataFrame(traces)
    tr.groupby(["kind", "window"]).latency.quantile(
        [0.10, 0.25, 0.5, 0.75, 0.90]
    ).to_csv(P / "latency.csv")
    g = pd.DataFrame(avg)
    rows = []
    for label, v in [("all", g), ("active", g[g.active == 1])]:
        for (h, m), a in v.groupby(["window", "method"]):
            other = (
                v[(v.window == h) & (v.method == "single")]
                .groupby("donor")
                .mean(numeric_only=True)
            )
            z = a.groupby("donor").mean(numeric_only=True)
            row = dict(scope=label, window=h, method=m, donors=len(z), queries=len(a))
            for k in ["mse", "occurrence", "rmse", "rel", "correct"]:
                diff = z[k] - other[k]
                lo, hi = ci(diff)
                row.update(
                    {
                        k: z[k].mean(),
                        k + "_diff": diff.mean(),
                        k + "_lo": lo,
                        k + "_hi": hi,
                    }
                )
            rows.append(row)
    write(P / "averaging_summary.csv", rows)


if __name__ == "__main__":
    main()
