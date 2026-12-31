from oracle import *
from itertools import combinations
from scipy.special import softmax


def record(y, p):
    v = measure(y, p)
    a = spikes(y)
    b = spikes(p)
    return dict(
        **v,
        mse=np.mean((y - p) ** 2),
        occ=int(len(b) > 0),
        hit=int(bool(len(a) * len(b))),
    )


def main():
    g = pd.read_csv(P / "repeat_model.csv").query("mode=='shared' and model=='mse'")
    rows = []
    for r in g.itertuples():
        guard()
        order = orders[r.cell]
        ix = [order.index(i) for i in r.test.split()]
        with np.load(old / f"cell{r.cell}.npz") as z:
            Y = z["y"][ix, :128].astype(float)
        rest = Y[:, :15].mean(1)
        sd = Y[:, :15].std(1)
        for i, y in enumerate(Y):
            other = np.delete(np.arange(len(Y)), i)
            u = Y[other]
            d = rest[other] - rest[i]
            t = np.array([int(o.split("_")[1]) for o in r.test.split()])
            assert (np.diff(t) > 0).all()
            alternatives = pd.DataFrame([record(y, p) for p in u]).mean().to_dict()

            def add(name, vals):
                rows.append(
                    dict(
                        donor=r.donor,
                        pA=r.pA,
                        n=r.n,
                        kind=r.kind,
                        i=i,
                        method=name,
                        **vals,
                    )
                )

            for name, p in dict(
                mean=u.mean(0),
                median=np.median(u, 0),
                rest=u[np.argmin(abs(d))],
                chron=u[np.argmin(abs(t[other] - t[i]))],
                weighted=softmax(-d * d / 2) @ u,
                state=softmax(-d * d / 2 - 2 * (sd[other] - sd[i]) ** 2) @ u,
            ).items():
                add(name, record(y, p))
            a = spikes(y)
            b = [spikes(v) for v in u]
            prob = np.mean([len(x) > 0 for x in b])
            hist = np.bincount([int(x[0]) for x in b if len(x)], minlength=128).astype(
                float
            )
            hist /= max(hist.sum(), 1)
            add(
                "random",
                dict(
                    **alternatives,
                    brier=(prob - int(len(a) > 0)) ** 2,
                    first_mass_2=hist[max(0, a[0] - 4) : a[0] + 5].sum()
                    if len(a)
                    else np.nan,
                    empirical_count=np.mean([len(x) for x in b]),
                    first_pmf=" ".join(map(str, hist)),
                ),
            )
            if i:
                add("last", record(y, Y[i - 1]))
                add("past", record(y, Y[:i].mean(0)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "loo.csv", index=False)
    result = []
    keys = [
        "rmse",
        "rel",
        "mse",
        "f0.5",
        "f1",
        "f2",
        "f5",
        "count_mae",
        "brier",
        "first_mass_2",
    ]

    def summary(method, subset, w, ref):
        delta = w.mse - ref.reindex(w.index).mse
        lo, hi = ci(delta)
        result.append(
            dict(
                method=method,
                subset=subset,
                donors=len(w),
                delta_vs_random=delta.mean(),
                lo=lo,
                hi=hi,
                **w.mean().to_dict(),
            )
        )

    for subset, mask in dict(
        all=df.n > 0,
        three=df.n >= 3,
        four=df.n >= 4,
        first=df.i == 0,
        last=df.i == df.n - 1,
        history=df.i > 0,
        **{k: df.kind == k for k in df.kind.unique()},
    ).items():
        u = (
            df[mask]
            .groupby(["method", "donor", "pA"])[keys]
            .mean()
            .groupby(level=[0, 1])
            .mean()
        )
        for m, w in u.groupby(level=0):
            if m in ["last", "past"] and subset not in ["history", "last"]:
                continue
            summary(m, subset, w.droplevel(0), u.loc["random"])
        if subset == "all":
            for m, v in (
                pd.read_csv(P / "repeat_model.csv")
                .query("mode=='measured' and model in ['rendered','mse']")
                .groupby("model")
            ):
                summary(
                    m,
                    subset,
                    v.rename(columns={"D": "mse"}).groupby("donor")[keys[:-1]].mean(),
                    u.loc["random"],
                )
    write(out / "references.csv", result)
    h = g.groupby("donor").count_change
    n = h.size()
    m = h.mean()
    within = (h.var() * (n - 1)).sum() / (n.sum() - len(n))
    between = (n * (m - g.count_change.mean()) ** 2).sum() / (len(n) - 1)
    var = (between - within) / ((n.sum() - (n**2).sum() / n.sum()) / (len(n) - 1))
    write(
        out / "drift.csv",
        [
            dict(
                within=within,
                donor_signed=var,
                donor_truncated=max(0, var),
                change=m.mean(),
                lo=ci(m)[0],
                hi=ci(m)[1],
            )
        ],
    )


if __name__ == "__main__":
    orders = {
        z["cell"]: z["order"]
        for name in ["fresh", "shift"]
        for z in json.loads(Path(f"phase18/{name}_sources.json").read_text())
        if z["eligible"]
    }
    main()
