from metrics import *
import pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations


def auc(id_, shift):
    a = np.r_[id_, shift]
    n = len(shift)
    return (rankdata(a)[len(id_) :].sum() - n * (n + 1) / 2) / (n * len(id_))


def main():
    paths = sorted((P / "raw").glob("*-choices.csv"))
    assert len(paths) == 24
    D = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    M = pd.concat(
        [pd.read_csv(p.with_name(p.name.replace("-choices", ""))) for p in paths],
        ignore_index=True,
    )
    assert (
        len(M) == 24 * 84 * 4
        and not M.duplicated(["system", "model", "study", "i", "seed"]).any()
    )
    M = M[M.study != "cal"]
    ens = M[M.seed == 0]
    idx = ["system", "study", "model"]
    metrics = [
        "rmse",
        "rel",
        "f1_1",
        "f1_0.5",
        "jac",
        "rho",
        "regret",
        "failure",
        "mae",
        "initial",
        "postsd",
        "inference_s",
    ]
    means = M[M.seed != 0].groupby(idx + ["i"])[metrics].mean().reset_index()
    means.groupby(idx)[metrics].mean().to_csv(P / "seed_means.csv")
    summary = ens.groupby(idx).mean(numeric_only=True).drop(columns=["seed", "i"])
    summary.to_csv(P / "ensemble.csv")
    D.groupby(idx + ["method", "mode"]).mean(numeric_only=True).drop(
        columns=["i", "choice"]
    ).to_csv(P / "decisions.csv")
    ranks = []
    paired = []
    risks = []
    ood = []
    for (s, k), g in means.groupby(["system", "study"]):
        a = g.groupby("model")[metrics].mean()
        for target in ["regret", "mae", "jac"]:
            n = sum(
                (a.loc[x, "rmse"] - a.loc[y, "rmse"])
                * (a.loc[x, target] - a.loc[y, target])
                < 0
                for x, y in combinations(a.index, 2)
            )
            ranks.append(
                dict(
                    system=s,
                    study=k,
                    target=target,
                    spearman=spearmanr(a.rmse, a[target]).statistic,
                    reversed=n,
                    pairs=15,
                    rmse_winner=a.rmse.idxmin(),
                    winner=a[target].idxmin(),
                    ties=int((a[target] == a[target].min()).sum()),
                )
            )
    for (s, k, m), g in ens.groupby(idx):
        for risk, target in [
            ("spread", "regret"),
            ("spread", "failure"),
            ("wave_spread", "rmse"),
            ("jac_spread", "jac"),
        ]:
            for f in [0.25, 0.5, 0.75, 1]:
                q = g.sort_values(risk).head(int(np.ceil(f * len(g))))
                risks.append(
                    dict(
                        system=s,
                        study=k,
                        model=m,
                        metric=target,
                        score=risk,
                        retain=f,
                        n=len(q),
                        risk=q[target].mean(),
                    )
                )
            if k == "id" and target != "failure":
                u = ens[(ens.system == s) & (ens.model == m) & (ens.study == "shift")]
                ood.append(
                    dict(system=s, model=m, score=risk, auc=auc(g[risk], u[risk]))
                )
    for (s, k, mode), g in D.groupby(["system", "study", "mode"]):
        ref = g[g.method == "random_verify"].set_index("i")
        for (m, method), v in g.groupby(["model", "method"]):
            if method == "random_verify":
                continue
            for metric in ["mae", "regret"] if mode == "base" else ["mae"]:
                delta = v.set_index("i")[metric] - ref[metric]
                assert delta.notna().all()
                mean, lo, hi = ci(delta)
                paired.append(
                    dict(
                        system=s,
                        study=k,
                        mode=mode,
                        model=m,
                        method=method,
                        minus="random_verify",
                        metric=metric,
                        n=len(delta),
                        delta=mean,
                        lo=lo,
                        hi=hi,
                    )
                )
    for k, r in [("ranking", ranks), ("paired", paired), ("risk", risks), ("ood", ood)]:
        write(P / (k + ".csv"), r)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (s, g) in zip(axes.flat, means[means.study == "id"].groupby("system")):
        for m, q in g.groupby("model"):
            x = q.rmse.mean()
            y = q.regret.mean()
            ax.scatter(x, y, label=m, s=46)
        ax.set(
            xlabel="Voltage RMSE (mV)" if s in ("hh", "hnn") else "Trace RMSE",
            ylabel="Mean design regret",
            title=s.upper(),
            xscale="log",
        )
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.savefig(P / "decisions.png", dpi=180)
    print(len(M), len(D), len(paired), len(ranks), len(ood), len(risks))


if __name__ == "__main__":
    main()
