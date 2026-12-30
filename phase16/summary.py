from library import *
from metrics import write
from intervals import ci
import pandas as pd


def paired(frame, group, method, ref, cols, f):
    rows = []
    for key, g in frame.groupby(group):
        for col in cols:
            a = g.pivot_table(index="i", columns=method, values=col, aggfunc="mean")
            if ref not in a:
                continue
            for m in a.columns:
                if m == ref:
                    continue
                x = (a[m] - a[ref]).dropna()
                mean, lo, hi = ci(x.values)
                rows.append(
                    dict(
                        zip(group, key if isinstance(key, tuple) else [key]),
                        metric=col,
                        comparator=m,
                        reference=ref,
                        n=len(x),
                        difference=mean,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(P / f, rows)


def summarize(n):
    g = pd.concat([pd.read_csv(C / f"choices-{n}-{i}.csv") for i in range(192, 384)])
    assert len(g) == 192 * 3 * 2 * (13 * 4 + 1)
    g["method"] = g.method.str.replace("random[0-9]+", "random", regex=True)
    cols = [
        "gain",
        "gap",
        "mae",
        "parameter_rmse",
        "weak",
        "outside",
        "linear_holdout_rmse",
        "design_seconds",
        "predict_s",
    ]
    q = ["split", "k", "count", "estimator"]
    g.groupby(q + ["method"])[cols].mean().to_csv(P / f"sequential-{n}.csv")
    paired(g, q, "method", "fixed", cols[:5], f"paired-{n}.csv")
    if n != "hnn":
        z = pd.concat(
            [pd.read_csv(C / f"holdout-{n}-{i}.csv") for i in range(192, 208)]
        )
        z.groupby(["method", "estimator"])[
            ["rmse", "rel", "f1_1", "f1_0.5"]
        ].mean().to_csv(P / f"holdout-{n}.csv")
    if (P / f"budget-{n}.csv").exists():
        z = pd.read_csv(P / f"budget-{n}.csv")
        paired(
            z,
            ["split"],
            "policy",
            "fixed",
            ["mae", "rmse", "spent"],
            f"budgetdiff-{n}.csv",
        )


if __name__ == "__main__":
    if (P / "nonlinear.csv").exists():
        z = pd.read_csv(P / "nonlinear.csv")
        cols = ["mae", "parameter_rmse", "weak", "rmse", "rel", "f1_1", "f1_0.5"]
        z.groupby(["arm", "method"])[
            cols + ["calls", "seconds", "outside", "success"]
        ].mean().to_csv(P / "hh-solver.csv")
        paired(z, ["arm"], "method", "center", cols, "hh-diff.csv")
        paired(z, ["method"], "arm", "fixed", cols, "hh-selection.csv")
    for n in sys.argv[1:]:
        summarize(n)
