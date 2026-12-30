from continuous import fit_and_test, P, write
from intervals import ci
import pandas as pd
import numpy as np


def main():
    arms = ["mixed", "scaled", "clock", "both"]
    for arm in arms:
        for seed in [11, 29, 67]:
            fit_and_test(arm, seed, band=True)
    g = pd.concat([pd.read_csv(f) for f in P.glob("band-*-*.csv")])
    keys = ["dt", "H", "seed", "i"]
    assert len(g) == 12 * 32 and not g.duplicated(keys + ["mode"]).any()
    metrics = ["rmse", "rel", "jac", "f1_1", "f1_0.5", "variation"]
    g.groupby(["mode", "dt", "H"])[metrics + ["floor", "cpu"]].mean().to_csv(
        P / "band.csv"
    )
    rows = []
    for (dt, h), s in g.groupby(["dt", "H"]):
        base = pd.read_csv(P / "continuous.csv")
        ref = base[(base["mode"] == "mixed") & (base.dt == dt) & (base.H == h)]
        np.testing.assert_allclose(
            s[s["mode"] == "mixed"][metrics[:5]].mean(),
            ref[metrics[:5]].iloc[0],
            rtol=1e-6,
            atol=1e-6,
        )
        for m in metrics:
            a = s.groupby(["i", "mode"])[m].mean().unstack()
            for q in arms[1:]:
                v = (a[q] - a.mixed).dropna().to_numpy()
                mu, l, u = ci(v)
                rows.append(
                    dict(
                        dt=dt,
                        H=h,
                        metric=m,
                        arm=q,
                        ref="mixed",
                        n=len(v),
                        delta=mu,
                        lo=l,
                        hi=u,
                    )
                )
    write(P / "band_diff.csv", rows)


if __name__ == "__main__":
    main()
