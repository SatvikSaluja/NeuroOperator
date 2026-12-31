from scoring import *
from itertools import combinations

sensitivity = []
scores = []
repeat = []
for index, (r, z) in enumerate(cells()):
    d = r["donor"]
    y = z["y"]
    a = z["a"]
    n = y.shape[1]
    with np.load(C / f"passive{d}.npz") as f:
        for m in ["fitted", "double"]:
            for j in [-2, -1]:
                scores.append(
                    dict(
                        model=m,
                        donor=d,
                        sweep=r["order"][j],
                        fit=512,
                        start=512,
                        end=n // 2,
                        **stats(y[j, 1024:], f[m + "_1024"][j, 1024:]),
                    )
                )
    for i, j in combinations(range(len(a)), 2):
        if round(a[i] * 1000, 1) != round(a[j] * 1000, 1):
            continue
        for h in [128, 2016]:
            repeat.append(
                dict(
                    donor=d,
                    a=r["order"][i],
                    b=r["order"][j],
                    ms=h // 2,
                    **stats(y[i, :h], y[j, :h]),
                )
            )
    if index >= 3:
        continue
    pre = y[:3, :15]
    sigma = max(0.1, (pre - pre.mean(1, keepdims=True)).std())
    J = np.stack([np.load(C / f"long-{d}-{k}.npz")["J"] for k in range(30)], 1)
    for h in [128, 256, 512, 1024, 2048, n]:
        A = J[:h]
        s, v = np.linalg.svd(A, full_matrices=False)[1:]
        V = (v.T / (3 / 0.15**2 + (s / sigma) ** 2)) @ v
        for k, name in enumerate(pd.read_csv(P / "hnn_local.csv").name.unique()):
            g = A[:, k]
            sensitivity.append(
                dict(
                    donor=d,
                    name=name,
                    ms=h // 2,
                    noise=sigma,
                    rms=np.mean(g * g) ** 0.5,
                    peak=max(abs(g)),
                    noise_limited=int(0.15 * np.sqrt(np.mean(g * g)) < sigma),
                    sd=np.sqrt(V[k, k]),
                    rank=sum(s > s.max() * 1e-6),
                )
            )
    with np.load(C / f"longpred{d}.npz") as pred, np.load(C / f"passive{d}.npz") as f:
        for m, p in [
            ("passive", f["fitted_128"]),
            ("default", pred["default"]),
            ("adapted", pred["fitted"]),
        ]:
            for st, en in [
                (0, 128),
                (128, 512),
                (512, 1024),
                (1024, 2016),
                (2016, n),
                (0, n),
            ]:
                for j in [-2, -1]:
                    scores.append(
                        dict(
                            model=m,
                            donor=d,
                            sweep=r["order"][j],
                            fit=64,
                            start=st // 2,
                            end=en // 2,
                            **stats(y[j, st:en], p[j, st:en]),
                        )
                    )
write(P / "long_local.csv", sensitivity)
write(P / "late.csv", scores)
write(P / "repeat.csv", repeat or [dict(pairs=0)])
