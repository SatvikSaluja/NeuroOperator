from design import *
from models import t, tensor, models, fit
from scipy.stats import spearmanr, kendalltau
import pandas as pd, itertools


@t.no_grad()
def run(n):
    x = drives(n)[1:33]
    d = dims[n]
    for model in models:
        for seed in [11, 29, 67]:
            path = C / f"rank-{n}-{model}-{seed}.csv"
            if path.exists():
                continue
            assert Path(f"phase15/cache/{n}-{model}-{seed}.pt").exists()
            m, state = fit(n, model, seed)
            rows = []
            for i in range(192, 320):
                guard()
                z = dict(np.load(C / f"{n}-{i}.npz"))
                a, b = params(n, i)
                e = 0.001 * np.eye(d)
                p = np.vstack([a, a + e, a - e])
                pp = tensor(p.repeat(32, 0))
                xx = tensor(np.tile(x, (len(p), 1)))
                y = (
                    t.cat([m(v, u) for v, u in zip(pp.split(128), xx.split(128))])
                    .numpy()
                    .astype(float)
                    * state["sd"].item()
                    + state["mu"].item()
                )
                y = y.reshape(len(p), 32, -1)
                J = ((y[1 : 1 + d] - y[1 + d :]) / 0.002).transpose(1, 2, 0)
                B, V = basis(z["F"])
                F = z["F"][1:33]
                truth = gain(B, V, F)
                G = info(n, J)
                score = gain(B, V, G)
                j = int(score.argmax())
                loss = truth.max() - truth[j]

                def rel(a, b):
                    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)

                r, _ = next(solve(n, i, z, [0, j + 1], observations(n, i, z), V))
                rows.append(
                    dict(
                        i=i,
                        model=model,
                        seed=seed,
                        mae=r["mae"],
                        jac=rel(J, z["J"][1:33]),
                        fisher=rel(G, F),
                        regret=loss,
                        hit=int(truth.argmax() == j),
                        failure=int(loss > 0.1 * truth.max()),
                        rho=spearmanr(truth, score).statistic,
                        tau=kendalltau(truth, score).statistic,
                        **metrics(z["y"][1:33], y[0], 0.5, n in ("hh", "hnn")),
                    )
                )
            write(path, rows)
            print(path, flush=True)
    g = pd.concat([pd.read_csv(f) for f in C.glob(f"rank-{n}-*.csv")])
    assert len(g) == 128 * 18
    g.to_csv(P / f"rank-{n}.csv", index=False)
    pairs = []
    for (i, s), a in g.groupby(["i", "seed"]):
        for p, q in itertools.combinations(a.sort_values("model").itertuples(), 2):
            pairs.append(
                dict(
                    i=i,
                    seed=s,
                    p=p.model,
                    q=q.model,
                    reverse=int((p.rmse - q.rmse) * (p.regret - q.regret) < 0),
                    matched=int(max(p.rmse, q.rmse) <= 1.1 * min(p.rmse, q.rmse)),
                    **{
                        k: getattr(p, k) - getattr(q, k)
                        for k in ["rmse", "jac", "fisher", "rho", "mae", "regret"]
                    },
                )
            )
    df = pd.DataFrame(pairs)
    df.groupby(["p", "q", "matched"]).agg(
        {
            "i": "size",
            "reverse": "mean",
            **{k: "mean" for k in ["rmse", "jac", "fisher", "rho", "mae", "regret"]},
        }
    ).to_csv(P / f"matched-{n}.csv")
    g["quartile"] = pd.qcut(g.rmse, 4, labels=False)
    g.groupby("quartile").failure.mean().to_csv(P / f"conditional-{n}.csv")
    for keys, label in [(["rmse"], "wave"), (["rmse", "jac"], "both")]:
        X = np.c_[np.ones(len(g)), np.log1p(g[keys].values)]
        for s in [0, 1]:
            test = g.i % 2 == s
            y = X[test] @ np.linalg.lstsq(X[~test], g.regret[~test], rcond=None)[0]
            g.loc[test, label] = (y - g.regret[test]) ** 2
    g.groupby("i")[["wave", "both"]].mean().to_csv(P / f"crossfit-{n}.csv")


if __name__ == "__main__":
    run(sys.argv[1])
