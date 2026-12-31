from common18 import *
import pandas as pd
from scipy.optimize import lsq_linear

names = pd.read_csv(P / "hnn_local.csv").name.unique()
pro = []
pert = []
directions = []
for r, z in list(cells())[:3]:
    d = r["donor"]
    i = np.argmax(z["a"][:3])
    y = z["y"][i]
    res = y[:512] - y[:15].mean() - np.load(C / f"origin{d}.npz")["v"]
    p = np.load(C / f"hnnfit{d}.npz")["p"] + 1
    pre = z["y"][:3, :15]
    sigma = max(0.1, (pre - pre.mean(1, keepdims=True)).std())
    J = np.stack([np.load(C / f"long-{d}-{k}.npz")["J"] for k in range(30)], 1)
    for n in [128, 256, 512, 1024, 2016]:
        guard()
        A = J[:n]
        s, V = np.linalg.svd(A, full_matrices=False)[1:]
        for j, v in enumerate(V):
            directions.append(
                dict(donor=d, ms=n // 2, order=j + 1, value=s[j], **dict(zip(names, v)))
            )
        for k, name in enumerate(names):
            if n > 512 and k % 10 != 5:
                continue
            with np.load(C / f"range{d}-{k}.npz") as f:
                delta = f["high"][:n] - f["low"][:n]
            pert.append(
                dict(
                    donor=d,
                    name=name,
                    ms=n // 2,
                    rms=np.linalg.norm(delta) / np.sqrt(n),
                    peak=max(abs(delta)),
                    sigma=sigma,
                    linear_rms=np.linalg.norm(0.30 * A[:, k]) / np.sqrt(n),
                    nonlinear_rmse=np.linalg.norm(delta - 0.30 * A[:, k]) / np.sqrt(n),
                )
            )
            if n > 512:
                continue
            sel = np.arange(30) != k
            results = []
            for gain in np.linspace(0.85, 1.15, 13):
                target = res[:n] - A[:, k] * (gain - p[k])
                fit = lsq_linear(
                    A[:, sel],
                    target,
                    bounds=(0.85 - p[sel], 1.15 - p[sel]),
                    method="bvls",
                    max_iter=100,
                )
                results.append(
                    dict(
                        donor=d,
                        ms=n // 2,
                        name=name,
                        gain=gain,
                        success=int(fit.success),
                        active=sum(fit.active_mask != 0),
                        nll=fit.cost / sigma**2,
                    )
                )
            low = min(t["nll"] for t in results)
            pro.extend(dict(**v, relative=v["nll"] - low) for v in results)
for key, rows in [("profiles", pro), ("range", pert), ("directions", directions)]:
    write(P / f"hnn_{key}.csv", rows)
