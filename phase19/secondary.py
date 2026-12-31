from base19 import *


def summary(scope):
    g = pd.read_csv(P / f"{scope}_scores.csv")
    idx = None
    key = "multi-96-96-24-300-0"
    out = []
    for mode in ["voltage", "events", "hybrid"]:
        a = g[(g.model == key) & (g["mode"] == mode)].copy()
        n = a.donor.nunique()
        idx = np.random.default_rng(19001).integers(0, n, (10000, n))

        def calc(v, k):
            if k == "occurrence":
                z = v["count"] > 0
                x = v.pred > 0
                num = (2 * (z & x)).values.reshape(-1, 2).sum(1)
                den = (z.astype(int) + x.astype(int)).values.reshape(-1, 2).sum(1)
            else:
                b = v.groupby("donor", sort=False)[k].mean()
                num = b.fillna(0).values
                den = b.notna().values
            with np.errstate(divide="ignore", invalid="ignore"):
                return num.sum() / den.sum(), num[idx].sum(1) / den[idx].sum(1)

        for ref in ["fitted", "adex", "always"]:
            b = g[g.model == "fitted" if ref == "always" else g.model == ref].copy()
            if ref == "always":
                b["pred"] = 1
            assert np.array_equal(
                a[["donor", "sweep"]].to_numpy(), b[["donor", "sweep"]].to_numpy()
            )
            for metric in (
                ["occurrence"]
                if ref == "always"
                else [
                    "occurrence",
                    "rmse",
                    "rel",
                    "sub",
                    "count_mae",
                    "f0.5",
                    "f1",
                    "f2",
                    "f5",
                ]
            ):
                x, u = calc(a, metric)
                y, w = calc(b, metric)
                delta = u - w
                delta = delta[np.isfinite(delta)]
                lo, hi = (
                    np.quantile(delta, [0.025, 0.975]) if len(delta) else [np.nan] * 2
                )
                out.append(
                    dict(
                        mode=mode,
                        comparator=ref,
                        metric=metric,
                        n=n,
                        estimate=x,
                        baseline=y,
                        difference=x - y,
                        lo=lo,
                        hi=hi,
                        valid=len(delta),
                    )
                )
    write(P / f"{scope}_secondary.csv", out)
    if scope != "evaluation":
        native = pd.read_csv(P / f"{scope}_native.csv")
        rows = []
        for m, a in native.groupby("model"):
            pos = a.native > 0
            pred = a.pred > 0
            rows.append(
                dict(
                    model=m,
                    donors=a.donor.nunique(),
                    sweeps=len(a),
                    positive=pos.sum(),
                    predicted=pred.sum(),
                    different=(a.native != a.binned).sum(),
                    occurrence=division(2 * sum(pos & pred), sum(pos) + sum(pred)),
                    **a.groupby("donor")[["f0.5", "f1", "f2", "f5"]]
                    .mean()
                    .mean()
                    .to_dict(),
                )
            )
        write(P / f"{scope}_native_summary.csv", rows)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        summary(s)
