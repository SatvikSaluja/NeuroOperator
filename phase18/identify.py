from scoring import *

names = [
    a + "_" + b
    for a in ["soma", "trunk", "basal"]
    for b in [
        "Na",
        "K",
        "leak",
        "Km",
        "Ca",
        "KCa",
        "ar",
        "tauCa",
        "cm",
        "L" if a == "trunk" else "Ra",
    ]
]
rows = []
pairs = []
sv = []
scores = []
for r, z in list(cells())[:3]:
    d = r["donor"]
    y = z["y"]
    pre = y[:3, :15]
    noise = max(0.1, (pre - pre.mean(1, keepdims=True)).std())
    gains = np.load(C / f"hnnfit{d}.npz")["p"] + 1
    for key, pred in [("fitted", np.load(C / f"passive{d}.npz")["fitted_128"])] + [
        (k, np.load(C / f"hnn{k}{d}.npz")["pred"]) for k in ["default", "fitted"]
    ]:
        for n in [128, 512]:
            for i in [-2, -1]:
                scores.append(
                    dict(
                        model="passive" if pred.shape[1] > 512 else key,
                        donor=d,
                        sweep=r["order"][i],
                        ms=n // 2,
                        **stats(y[i, :n], pred[i, :n]),
                    )
                )
    ref = None
    for dt in [0.025, 0.0125]:
        for h in [0.001, 0.0001]:
            J = np.stack(
                [np.load(C / f"jac-{d}-{dt}-{h}-{k}.npz")["J"] for k in range(30)], 1
            )
            if ref is None:
                ref = J
            for n in [128, 256, 512]:
                base = dict(donor=d, ms=n // 2, dt=dt, step=h, noise=noise)
                A = J[:n]
                u, s, v = np.linalg.svd(A, full_matrices=False)
                F = A.T @ A / noise**2
                prior = 0.15 / np.sqrt(3)
                V = (v.T / (1 / prior**2 + (s / noise) ** 2)) @ v
                norms = np.linalg.norm(A, axis=0)
                scale = np.maximum(1e-20, norms)
                cos = (A / scale).T @ (A / scale)
                sv.append(
                    dict(
                        **base,
                        rank=sum(s > s.max() * 1e-6),
                        **{f"s{i}": x for i, x in enumerate(s)},
                    )
                )
                for k, name in enumerate(names):
                    mag = norms[k] / np.sqrt(n)
                    rows.append(
                        dict(
                            **base,
                            name=name,
                            gain=gains[k],
                            rms=mag,
                            active=int(mag >= 1e-6),
                            noise_limited=int(mag * 0.15 < noise),
                            confounded=int(np.any(np.delete(abs(cos[k]), k) > 0.95)),
                            local_sd=np.sqrt(V[k, k]),
                            prior_sd=prior,
                            rms_change=np.sqrt(np.mean((ref[:n, k] - A[:, k]) ** 2)),
                        )
                    )
                    for j in range(k + 1):
                        pairs.append(
                            dict(
                                **base,
                                a=name,
                                b=names[j],
                                fisher=F[k, j],
                                cos=cos[k, j],
                                posterior_corr=V[k, j] / np.sqrt(V[k, k] * V[j, j]),
                            )
                        )
for name, g in [
    ("local", rows),
    ("matrix", pairs),
    ("spectrum", sv),
    ("scores", scores),
]:
    write(P / f"hnn_{name}.csv", g)
