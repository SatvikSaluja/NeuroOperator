from design import *
import json
from sklearn.neural_network import MLPRegressor
import pandas as pd


def panel(p):
    return json.load(open(Path(p) / "sources.json"))


def read(p, r):
    z = np.load(Path(p) / f"cache/allen{r['cell']}.npz")
    y = z["y"]
    rest = y[:, :15].mean(1)
    return z["a"], y - rest[:, None], rest


prior = panel("phase15")
test = panel("phase16")
assert len(test) == 64 and len(set(r["donor"] for r in test)) == 64
assert not set(r["donor"] for r in test) & set(r["donor"] for r in prior)
data = [read("phase15", r) for r in prior if r.get("eligible")]
X = np.concatenate([a for a, y, r in data])[:, None]
Y = np.vstack([y for a, y, r in data])
nets = []
for seed in seeds:
    guard()
    idx = np.random.default_rng(seed).integers(len(X), size=len(X))
    nets.append(
        MLPRegressor(
            hidden_layer_sizes=(32, 32),
            activation="tanh",
            solver="lbfgs",
            max_iter=500,
            random_state=seed,
        ).fit(X[idx] * 4, Y[idx] / 20)
    )


def posterior(pred, k, read):
    mu = pred.mean(0)
    # Empirical covariance in sweep space, averaged across time, with one mV observation SD.
    D = pred - mu
    K = np.einsum("sat,sbt->ab", D, D) / (4 * 128)
    W = np.linalg.solve(K[np.ix_(k, k)] + np.eye(len(k)), K[k]).T
    return mu + W @ (read(k) - mu[k]), np.diag(K - W @ K[k])


def select(a, pred, read, arm, s):
    k = [0]
    r = np.random.default_rng(s)
    while len(k) < 3:
        j = sorted(set(range(len(a))) - set(k))
        if arm == "fixed":
            idx = j[0]
        if arm == "random":
            idx = r.choice(j)
        if arm == "diverse":
            idx = j[abs(a[j, None] - a[k]).min(1).argmax()]
        if arm == "response":
            w = -np.mean((pred[:, k] - read(k)) ** 2, axis=2).sum(1) / 200
            w = np.exp(w - w.max())
            w /= w.sum()
            mean = np.einsum("s,sat->at", w, pred)
            variance = np.einsum("s,sat->at", w, (pred - mean) ** 2).mean(1)
            idx = j[variance[j].argmax()]
        if arm == "adaptive":
            _, v = posterior(pred, k, read)
            idx = j[v[j].argmax()]
        k.append(int(idx))
    return k


rows = []
for r in test:
    guard()
    if not r.get("eligible"):
        continue
    a, y, rest = read("phase16", r)
    pred = np.stack([m.predict(a[:, None] * 4) * 20 for m in nets])
    for arm in ["fixed", "random", "diverse", "adaptive", "response"]:
        for s in seeds if arm == "random" else [0]:
            k = select(a[:-2], pred[:, :-2], lambda ids: y[ids], arm, s)
            assert max(k) < len(a) - 2
            estimates = {"net": posterior(pred, k, lambda ids: y[ids])[0]}
            for degree in [1, 3]:
                G = a[:, None] ** np.arange(degree + 1)
                estimates["linear" if degree == 1 else "cubic"] = G @ np.linalg.solve(
                    G[k].T @ G[k] + 0.01 * np.eye(degree + 1), G[k].T @ y[k]
                )
            R = a[:, None] * (1 - np.exp(-np.maximum(np.arange(128) - 15, 0) / 30))
            estimates["passive"] = R * np.sum(R[k] * y[k]) / np.sum(R[k] ** 2)
            for j in [-2, -1]:
                actual = y[j] + rest[j]
                for m, u in estimates.items():
                    rows.append(
                        dict(
                            i=r["donor"],
                            cell=r["cell"],
                            protocol=r["order"][j],
                            selected=" ".join(r["order"][l] for l in k),
                            spike=int(np.any((actual[:-1] < 0) & (actual[1:] >= 0))),
                            arm=arm,
                            seed=s,
                            model=m,
                            **metrics(actual[None], (u[j] + rest[j])[None], 0.5, True),
                        )
                    )
write(P / "mouse.csv", rows)
g = pd.DataFrame(rows)
cols = ["rmse", "rel", "f1_1", "f1_0.5"]
diff = []
for label, frame in [
    ("all", g),
    ("silent", g[g.spike == 0]),
    ("spiking", g[g.spike == 1]),
]:
    for model, df in frame.groupby("model"):
        agg = df.groupby(["i", "arm"])[cols].mean()
        for col in cols:
            z = agg[col].unstack()
            for policy in ["adaptive", "response"]:
                for ref in ["fixed", "random", "diverse"]:
                    x = (z[policy] - z[ref]).dropna()
                    m, l, h = ci(x.values)
                    diff.append(
                        dict(
                            policy=policy,
                            group=label,
                            model=model,
                            metric=col,
                            baseline=ref,
                            donors=len(z),
                            defined=len(x),
                            adaptive=z[policy].mean(),
                            reference=z[ref].mean(),
                            delta=m,
                            lo=l,
                            hi=h,
                        )
                    )
write(P / "mouse_diff.csv", diff)
