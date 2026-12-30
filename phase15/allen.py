from metrics import *
import json


def pick(a, read, method, seed):
    rng = np.random.default_rng(seed)
    X = a[:, None] ** np.arange(4)
    taken = [0]
    for _ in range(2):
        rest = sorted(set(range(len(a))) - set(taken))
        H = X[taken].T @ X[taken] + 0.01 * np.eye(4)
        W = np.linalg.eigh(H)[1][:, :2] if method != "D" else np.eye(4)
        Z = X[rest] @ W
        score = np.log1p(((Z @ np.linalg.inv(W.T @ H @ W)) * Z).sum(1))
        if method == "adaptive":
            best = min(taken, key=lambda j: abs(read(j).max()))
            score *= 1 + np.exp(-abs(a[rest] - a[best]) / 0.15)
        if method == "maximin":
            score = np.min(abs(a[rest, None] - a[taken]), 1)
        if method == "random":
            score = rng.random(len(rest))
        if method == "fixed":
            score = np.arange(len(rest)) * -1
        taken.append(rest[np.argmax(score)])
    return taken


def evaluate():
    rows = []
    diff = []
    records = json.load(open(P / "sources.json"))
    assert len(records) == 12
    names = ["random", "fixed", "maximin", "D", "weak", "adaptive"]
    for r in records:
        if not r.get("eligible"):
            continue
        z = np.load(C / f"allen{r['cell']}.npz")
        a, y = z["a"], z["y"]
        X = a[:, None] ** np.arange(4)
        rest = y[:, :15].mean(1, keepdims=True)
        for m in names:
            for seed in seeds if m == "random" else [0]:
                k = pick(a[:-2], lambda j: y[j], m, seed)
                b = np.linalg.solve(
                    X[k].T @ X[k] + 0.01 * np.eye(4), X[k].T @ (y[k] - rest[k])
                )
                v = rest[-2:] + X[-2:] @ b
                q = metrics(y[-2:], v, 0.5, True)
                q["rmse"] = np.sqrt(((y[-2:] - v) ** 2).mean(1)).mean()
                rows.append(
                    dict(
                        cell=r["cell"],
                        method=m,
                        seed=seed,
                        selected=" ".join(r["order"][j] for j in k),
                        **q,
                    )
                )
    if not rows:
        return
    write(P / "allen.csv", rows)
    for m in names[:-1]:
        for metric in q:

            def avg(i, name):
                z = [u[metric] for u in rows if u["cell"] == i and u["method"] == name]
                return np.mean(z)

            delta = np.array(
                [
                    avg(i, "adaptive") - avg(i, m)
                    for i in sorted(set(z["cell"] for z in rows))
                ]
            )
            mean, lo, hi = ci(delta)
            diff.append(
                dict(
                    adaptive_minus=m,
                    metric=metric,
                    n=np.isfinite(delta).sum(),
                    mean=mean,
                    lo=lo,
                    hi=hi,
                )
            )
    write(P / "allen_diff.csv", diff)


if __name__ == "__main__":
    evaluate()
