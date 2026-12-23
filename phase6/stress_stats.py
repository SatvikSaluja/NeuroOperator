import matplotlib.pyplot as plt
from base import cfg, np, run
from scipy.stats import rankdata
from stress_model import models, read

from evaluate import crossings, rmse, row, scores, write


def auc(y, p):
    n = y.sum()
    return (
        (rankdata(p)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        if n and n < len(y)
        else np.nan
    )


arms = ["frozen", "weak", "mixed", "jitter", "rollout", "direct"]
keys = [str(float(g)) for g in cfg["gain"]]
allerr = {}
curves = {}


def collect(split, n, settings, methods):
    d = read(split, n)
    for k in settings:
        y = d[k]
        for arm in methods:
            vals = []
            ff = []
            pred = []
            pop = []
            for s in cfg["seeds"]:
                source = "frozen" if arm == "forced" else arm
                with np.load(models / f"{split}-{n}-{k}-{source}-{s}.npz") as f:
                    a = f["forced" if arm == "forced" else "a"]
                e = rmse(a, y)
                vals.append(e.mean(1))
                pop.append([e[:, ::2].mean(), e[:, 1::2].mean()])
                pred.append(a)
                met = scores(a.reshape(-1, 128), y.reshape(-1, 128))
                ff.append(met["f1"])
                row("seed", split=split, ncells=n, setting=k, arm=arm, seed=s, **met)
            v = np.mean(vals, 0)
            allerr[split, n, k, arm] = v
            f1 = np.mean(ff)
            curves[split, n, k, arm] = (v.mean(), f1)
            w = np.random.default_rng(3215).integers(len(v), size=(10000, len(v)))
            lo, hi = np.quantile(v[w].mean(1), [0.025, 0.975])
            row(
                "summary",
                split=split,
                ncells=n,
                setting=k,
                arm=arm,
                mean=v.mean(),
                low=lo,
                high=hi,
                f1=f1,
                E=np.mean(pop, 0)[0],
                I=np.mean(pop, 0)[1],
                fail=int(v.mean() > 10 or f1 < 0.90),
            )
            if arm == "frozen" and split in ["cal", "test"]:
                a = np.array(pred)
                rate = crossings(a)[:, :, :, :32].mean((0, 2, 3)) * 2000
                spread = np.sqrt(a.var(0).mean((1, 2)))
                risk[split, k] = np.stack(
                    [np.full_like(v, float(k)), rate, spread, v], 1
                )


def paired(a, b):
    v = allerr[a] - allerr[b]
    w = np.random.default_rng(88712).integers(len(v), size=(10000, len(v)))
    lo, hi = np.quantile(v[w].mean(1), [0.025, 0.975])
    row(
        "paired",
        candidate="/".join(map(str, a)),
        control="/".join(map(str, b)),
        delta=v.mean(),
        low=lo,
        high=hi,
        wins=int((v < 0).sum()),
    )


risk = {}
collect("cal", 16, keys, ["frozen"])
collect("test", 16, keys, arms + ["forced"])
collect("mid", 16, ["2.5", "3.0", "3.5"], ["frozen", "mixed"])
collect("general", 16, ["base", "low", "high", "short", "long", "hetero"], ["frozen"])
collect("l5", 16, ["base"], ["frozen"])
sizes = [16, 32, 64, 128]
for n in sizes:
    collect("size", n, ["base"], ["frozen"])


def test(k, arm):
    return ("test", 16, k, arm)


paired(test("4.0", "frozen"), test("1.0", "frozen"))
for k in keys:
    for arm, ctrl in [
        ("mixed", "weak"),
        ("jitter", "mixed"),
        ("rollout", "mixed"),
        ("mixed", "frozen"),
        ("direct", "frozen"),
        ("frozen", "forced"),
    ]:
        paired(test(k, arm), test(k, ctrl))
for k in ["low", "high", "short", "long", "hetero"]:
    paired(("general", 16, k, "frozen"), ("general", 16, "base", "frozen"))
paired(("l5", 16, "base", "frozen"), ("general", 16, "base", "frozen"))
for n in sizes[1:]:
    paired(("size", n, "base", "frozen"), ("size", 16, "base", "frozen"))
# Logistic regression on calibration cases. Early spike rate is predicted, never observed.
from scipy.optimize import minimize
from scipy.special import expit

cal, te = [np.concatenate([risk[t, k] for k in keys]) for t in ("cal", "test")]


def design(x):
    z = (x[:, :3] - cal[:, :3].mean(0)) / cal[:, :3].std(0)
    return np.c_[np.ones(len(z)), z]


X = design(cal)
res = minimize(
    lambda b: (
        (np.logaddexp(0, X @ b) - (cal[:, 3] > 10) * (X @ b)).sum()
        + 0.5 * b[1:] @ b[1:]
    ),
    np.zeros(4),
    method="BFGS",
)
assert res.success or np.linalg.norm(res.jac) < 1e-4
risk_score = expit(design(te) @ res.x)
for j, (g, r, u, v) in enumerate(te):
    row(
        "risk",
        case=j % 64,
        gain=g,
        predicted_rate=r,
        disagreement=u,
        risk=risk_score[j],
        error=v,
    )
for tag, idx in [
    ("all", np.arange(len(te))),
    *[(k, np.where(te[:, 0] == float(k))[0]) for k in keys],
]:
    for label, prob in zip(
        ["gain", "rate", "spread", "combined"], [*te[:, :3].T, risk_score]
    ):
        p = prob[idx]
        y = te[idx, 3] > 10
        flag = p >= 0.5 if label == "combined" else None
        row(
            "screen",
            setting=tag,
            score=label,
            n=len(y),
            failures=y.sum(),
            auc=auc(y, p),
            flagged=flag.sum() if flag is not None else "",
            caught=(flag & y).sum() if flag is not None else "",
            brier=((p - y) ** 2).mean() if flag is not None else "",
        )
# Cluster schedules across all five coupling levels.
ix = np.random.default_rng(6819).integers(64, size=(2000, 64))
idx = (ix[:, None, :] + 64 * np.arange(5)[None, :, None]).reshape(len(ix), -1)


def resample(p):
    return np.array([auc(te[b, 3] > 10, p[b]) for b in idx])


combined = resample(risk_score)
for label, prob in [("gain", te[:, 0]), ("spread", te[:, 2]), ("combined", risk_score)]:
    vals = resample(prob)
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    l, h = np.nanquantile(combined - vals, [0.025, 0.975])
    row(
        "auc",
        label=label,
        low=lo,
        high=hi,
        combined_minus_score_low=l,
        combined_minus_score_high=h,
    )
write()
fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
for a in arms + ["forced"]:
    levels = sorted(
        keys + (["2.5", "3.0", "3.5"] if a in ["frozen", "mixed"] else []), key=float
    )
    v = np.array(
        [curves[("mid", 16, k, a) if k not in keys else test(k, a)] for k in levels]
    )
    for j in range(2):
        axs[j].plot(
            list(map(float, levels)),
            v[:, j],
            marker=".",
            label=a,
            ls="--" if a == "forced" else "-",
        )
for ax, t, h in zip(axs[:2], ["Voltage RMSE (mV)", "Spike F1 within 1 ms"], [10, 0.9]):
    ax.axhline(h, color="0.5", ls=":")
    ax.set(xlabel="Coupling multiplier", ylabel=t, xscale="log")
    ax.set_xticks(cfg["gain"], keys)
for k in ["frozen"]:
    axs[2].plot(
        sizes, [curves["size", n, "base", k][0] for n in sizes], "o-", color="#205374"
    )
axs[2].set(
    xlabel="Cells at unit coupling",
    ylabel="Frozen RMSE (mV)",
    xticks=sizes,
    ylim=(0, None),
)
for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=7,
    frameon=False,
)
fig.savefig(run / "sweep.png", dpi=180)
