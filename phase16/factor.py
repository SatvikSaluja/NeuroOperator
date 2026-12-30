from library import *
from metrics import write
from scipy.optimize import lsq_linear
from collections import defaultdict

R = Path("phase15/cache")
out = defaultdict(list)
for d in [10, 20, 30]:
    default = np.load(R / f"jac/{d}-0-default-0.025-0.001.npz")
    for i in range(32):
        guard()
        z = np.load(R / f"input/{d}-{i}.npz")
        t = np.load(R / f"jac/{d}-{i}-truth-0.025-0.001.npz")
        N = np.random.default_rng(166000 + i).normal(size=256)
        for seed in [0] + ([11, 29, 67, 83, 97] if d == 30 else []):
            for k in [d] if seed == 0 else [10, 20, 30]:
                ids = (
                    np.arange(d)
                    if seed == 0
                    else np.random.default_rng(seed).permutation(d)[:k]
                )
                M = default["J"][ids, :2].reshape(k, -1).T
                diff = 0.3 * (z["truth"][ids] - 0.5)
                u = (t["y"][:2] - default["y"][:2]).flatten() if not seed else M @ diff
                for sigma in [0, 1]:
                    y = u + sigma * N
                    E = {}
                    if not sigma and not seed:
                        for arm in ["hybrid", "cma", "abc"]:
                            E[arm] = 0.3 * (z[arm] - 0.5)
                    for lam in [1, 1600]:
                        E["ridge" + str(lam)] = np.clip(
                            np.linalg.solve(M.T @ M + lam * np.eye(k), M.T @ y),
                            -0.15,
                            0.15,
                        )
                    E["bounded"] = lsq_linear(
                        np.vstack([M, np.eye(k)]),
                        np.r_[y, np.zeros(k)],
                        bounds=(-0.15, 0.15),
                        method="bvls",
                    ).x
                    for loc, q in [("truth", t), ("default", default)]:
                        _, s, V = np.linalg.svd(
                            q["J"][ids, :2].reshape(k, -1).T, full_matrices=False
                        )
                        for method, p in E.items():
                            err = p - diff
                            out[(k, seed, sigma, loc, method)].append(
                                [
                                    np.sum((V[-k // 2 :] @ err) ** 2),
                                    err @ err,
                                    np.mean(abs(err)),
                                    s[k // 2] / s[0],
                                    np.sum(s < 1e-8 * s[0]),
                                    np.sum(ids % 10 == 5),
                                ]
                            )
rows = []
for key, x in out.items():
    a = np.array(x)
    w = np.random.default_rng(161).multinomial(32, np.ones(32) / 32, 5000) @ a[:, :2]
    lo, hi = np.quantile(w[:, 0] / w[:, 1], [0.025, 0.975])
    rows.append(
        dict(
            zip(["d", "shuffle", "noise", "location", "method"], key),
            fraction=a[:, 0].sum() / a[:, 1].sum(),
            lo=lo,
            hi=hi,
            mae=a[:, 2].mean(),
            relative_mid=a[:, 3].mean(),
            near_zero=a[:, 4].mean(),
            kca=a[:, 5].mean(),
        )
    )
write(P / "factor.csv", rows)
