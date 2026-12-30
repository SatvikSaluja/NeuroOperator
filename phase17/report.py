from pilot import *
import pandas as pd
from scipy.stats import norm


def describe(d):
    x = np.asarray(d)
    n = len(x)
    rng = np.random.default_rng(17073)
    lo, hi = np.quantile(rng.choice(x, (10000, n)).mean(1), [0.025, 0.975])
    sd = x.std(ddof=1)
    return dict(
        n=n,
        mean=x.mean(),
        median=np.median(x),
        sd=sd,
        lo=lo,
        hi=hi,
        effect=x.mean() / sd if sd else np.nan,
        win=sum(x < 0),
        tie=sum(x == 0),
        loss=sum(x > 0),
        worst=np.sort(x)[-int(np.ceil(n / 10)) :].mean(),
    )


def report(n):
    g = pd.concat(
        [pd.read_csv(C / f"pilot-{i}.csv") for i in range(n)], ignore_index=True
    )
    assert (
        len(g) == 98 * n
        and not g.duplicated(["i", "noise", "method", "lam", "stage"]).any()
    )
    assert (g.fit_calls <= 8).all() and np.isfinite(g.rmse).all()
    assert all(abs(np.fromstring(u, sep=" ")).max() <= 0.15000001 for u in g.estimate)
    f = P / f"raw{n}.csv"
    g.to_csv(f.with_suffix(".tmp"), index=False)
    f.with_suffix(".tmp").replace(f)
    cols = [
        "mae",
        "param_rmse",
        "weak",
        "strong",
        "rmse",
        "rel",
        "f1_1",
        "f1_0.5",
        "move",
        "bounds",
        "fit_calls",
        "cpu",
        "wall",
    ]
    arm = g.method.where(
        ~((g.stage == 1) & g.method.isin(["legacy", "bounded"])), g.method + "_first"
    )
    first = g[arm != g.method].copy()
    first["method"] = arm[arm != g.method]
    z = pd.concat([g[g.selected == 1], first])
    ids = ["noise", "method", "lam"]
    # The selected iterate still costs every proposal, including rejected steps.
    for col in ["fit_calls", "cpu", "wall"]:
        total = g.groupby(["i", "noise", "method", "lam"])[col].transform("max")
        z.loc[z.method.isin(["legacy", "bounded"]), col] = total.loc[
            z.index[z.method.isin(["legacy", "bounded"])]
        ].to_numpy()
    table = z.groupby(ids)[cols].mean().reset_index()
    table["eligible"] = False
    table["frontier"] = False
    output = []
    for noise, t in table.groupby("noise"):
        limit = t.loc[t.method == "legacy_first", "rmse"].iloc[0]
        table.loc[t.index, "eligible"] = t.rmse <= limit
        v = t[["mae", "rmse", "weak", "cpu"]].values
        table.loc[t.index, "frontier"] = [
            not np.any((v <= r).all(1) & (v < r).any(1)) for r in v
        ]
        frame = z[z.noise == noise]
        base = frame[frame.method == "legacy"].set_index("i").sort_index()
        for (method, lam), m in frame.groupby(["method", "lam"]):
            m = m.set_index("i").sort_index()
            assert len(m) == n
            for col in ["mae", "rmse", "weak", "rel"]:
                output.append(
                    dict(
                        noise=noise,
                        method=method,
                        lam=lam,
                        metric=col,
                        **describe(m[col] - base[col]),
                    )
                )
    table.to_csv(P / f"means{n}.csv", index=False)
    write(P / f"paired{n}.csv", output)
    best = table[table.eligible].sort_values("mae").drop_duplicates(["noise", "method"])
    best.to_csv(P / f"development{n}.csv", index=False)


if __name__ == "__main__":
    report(int(sys.argv[1]))
