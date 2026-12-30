from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

P = Path("phase17")
R = Path("phase15/cache")
names = [
    s + "." + v
    for s in ["soma", "apical_trunk", "basal_1"]
    for v in [
        "Na",
        "K",
        "leak",
        "Km",
        "Ca",
        "KCa",
        "ar",
        "tauCa",
        "cm",
        "L" if s == "apical_trunk" else "Ra",
    ]
]
rows = []
pars = []
spec = []
for d in [10, 20, 30]:
    for i in range(32):
        z = np.load(R / f"input/{d}-{i}.npz")
        truth = 0.3 * (z["truth"] - 0.5)
        for path in sorted((R / "jac").glob(f"{d}-{i}-truth-*.npz")):
            _, _, _, dt, h = path.stem.split("-")
            X = np.load(path)["J"]
            for label, j in [("fit", X[:, :2]), ("probe", X[:, 2:])]:
                M = j.reshape(d, -1).T
                _, s, V = np.linalg.svd(M, full_matrices=False)
                for k in range(d):
                    spec.append(
                        [d, i, dt, h, label, k, s[k], names[k], np.linalg.norm(M[:, k])]
                    )
                for method in ["center", "hybrid", "abc", "cma"]:
                    u = np.zeros(d) if method == "center" else 0.3 * (z[method] - 0.5)
                    e = u - truth
                    w = V[d // 2 :].T @ (V[d // 2 :] @ e)
                    rows.append(
                        [
                            d,
                            i,
                            dt,
                            h,
                            label,
                            method,
                            np.mean(abs(e)),
                            e @ e,
                            w @ w,
                            (e - w) @ (e - w),
                            np.linalg.norm(M @ e),
                            np.linalg.norm(u),
                            sum(s > s[0] * 1e-6),
                            s[0] / s[-1] if s[-1] else np.inf,
                        ]
                    )
                    if dt == "0.025" and h == "0.001" and label == "fit":
                        for k in range(d):
                            pars.append(
                                [
                                    d,
                                    i,
                                    method,
                                    names[k],
                                    u[k],
                                    e[k],
                                    abs(e[k]),
                                    e[k] ** 2,
                                    w[k] ** 2,
                                    int(abs(u[k]) >= 0.1499999),
                                ]
                            )


def table(x, cols, name):
    f = pd.DataFrame(x, columns=cols.split())
    f.to_csv(P / (name + ".csv"), index=False)
    return f


table(
    rows,
    "d i dt h protocol estimator mae total weak strong weighted displacement rank condition",
    "profiles",
)
table(spec, "d i dt h protocol index singular coordinate column_norm", "spectrum")
f = table(
    pars,
    "d i estimator coordinate estimate error abs square weak saturated",
    "coordinates",
)
g = f.groupby(["d", "estimator", "coordinate"])
a = g.agg(
    mae=("abs", "mean"),
    bias=("error", "mean"),
    variance=("error", "var"),
    mse=("square", "mean"),
    weak=("weak", "mean"),
    saturation=("saturated", "mean"),
)
a["rmse"] = np.sqrt(a.mse)
a["share"] = a.mse / a.groupby(level=[0, 1]).mse.transform("sum")
a.to_csv(P / "parameters.csv")
f.pivot(index=["d", "estimator", "i"], columns="coordinate", values="error").groupby(
    level=[0, 1]
).corr().to_csv(P / "error_corr.csv")
b = a.loc[30].weak.unstack().T.loc[names]
fig, ax = plt.subplots(figsize=(5, 8))
im = ax.imshow(b, aspect="auto", cmap="magma")
ax.set_xticks(range(4), b.columns)
ax.set_yticks(range(30), names)
fig.colorbar(im, label="Mean squared weak projection", ax=ax)
fig.tight_layout()
fig.savefig(P / "weak.png", dpi=150)
print(b.hybrid.nlargest(4))
