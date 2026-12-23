from common import C, P, np, learn, metrics, mean, write, seeds, spikes, csv, sys
from scipy.special import expit
from scipy.optimize import minimize
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(P / "cells.csv")))


def data(split):
    ids = []
    amp = []
    y = []
    keys = []
    for r in rows:
        if r["split"] != split or int(r["used"]) == 0:
            continue
        d = np.load(C / (r["cell"] + ".npz"))
        ids.extend([r["cell"]] * len(d["y"]))
        amp.extend(d["amp"])
        y.extend(d["y"])
        keys.extend(d["key"])
    assert len(set(ids)) >= 3
    x = np.zeros((len(ids), 3, 128))
    x[:, 0, 16:] = np.array(amp)[:, None] / 1000
    return (x, np.ones((len(x), 4)), np.array(y)), np.array(ids), keys


train, fit_ids, _ = data("fit")
name = sys.argv[2]
if name == "noise":
    from noise import noise_data

    test, ids, keys = noise_data(rows)
else:
    test, ids, keys = data("test")
assert not set(fit_ids) & set(ids)
x, p, y = test


def lif():
    rest = train[2][:, :16].mean()
    v = np.full(len(x), rest)
    hold = np.zeros(len(x))
    out = np.empty_like(y)
    for t in range(128):
        v += (rest - v + 150 * x[:, 0, t]) * (1 - np.exp(-0.5 / 20)) * (hold <= 0)
        hit = v >= rest + 15
        out[:, t] = np.where(hit, 30, v)
        v[hit] = rest
        hold = np.where(hit, 4, hold - 1)
    return out


def glm():
    def design(x):
        a = x[:, 0]
        z = np.zeros((*a.shape, 11))
        z[:, :, 0] = 1
        z[:, :, 1] = a
        z[:, :, 2] = np.arange(128) / 128
        for t in range(128):
            z[:, t, 3] = 0.975309912 * z[:, t - 1, 3] + 0.024690088 * a[:, t]
        return z

    taps = [1, 2, 4, 8, 16, 32]
    z = design(train[0])
    s = spikes(train[2])
    for j, k in enumerate(taps):
        z[:, k:, 4 + j] = s[:, :-k]
    X = z[:, :, :10].reshape(-1, 10)
    b = s.flatten().astype(float)

    def obj(w):
        h = X @ w
        return np.sum(np.logaddexp(0, h) - b * h) + 0.5 * w[1:] @ w[1:], X.T @ (
            expit(h) - b
        ) + np.r_[0, w[1:]]

    fit = minimize(
        obj, np.zeros(10), jac=True, method="L-BFGS-B", options={"maxiter": 1000}
    )
    assert fit.success, fit.message
    z[:, :, 10] = s
    v = z.reshape(-1, 11)
    beta = np.linalg.solve(
        v.T @ v + 0.001 * np.diag([0] + [1] * 10), v.T @ train[2].flatten()
    )
    for seed in seeds:
        rng = np.random.default_rng(seed)
        z = design(x)
        for t in range(128):
            for j, k in enumerate(taps):
                if t >= k:
                    z[:, t, 4 + j] = z[:, t - k, 10]
            z[:, t, 10] = rng.random(len(x)) < expit(z[:, t, :10] @ fit.x)
        yield seed, z @ beta, z[:, :, 10].astype(bool)


def preds():
    if name in ("nofit", "noise"):
        yield "frozen", 11, learn("real", train, test, 11, "frozen"), None
        if name == "nofit":
            return
    yield "LIF", 0, lif(), None
    for s, a, e in glm():
        yield "GLM", s, a, e
    for arm in ("scratch", "tune"):
        for s in seeds:
            yield arm, s, learn("real", train, test, s, arm), None


allrows = []
curves = []
for arm, s, a, ev in preds():
    events = spikes(a) if ev is None else ev
    np.savez_compressed(
        C / (("noise" if name == "noise" else "real") + f"-{arm}-{s}.npz"),
        a=a,
        events=events,
    )
    for cell in np.unique(ids):
        ix = ids == cell
        allrows.append(
            dict(cell=cell, model=arm, seed=s, **metrics(a[ix], y[ix], 16, events[ix]))
        )
    for i, cell in enumerate(ids):
        v, w = [np.flatnonzero(z[16:]) for z in (spikes(y[i]), events[i])]
        curves.append(
            dict(
                model=arm,
                seed=s,
                cell=cell,
                sweep=keys[i],
                pA=x[i, 0, 16:].mean() * 1000
                if name == "noise"
                else x[i, 0, -1] * 1000,
                true=len(v),
                pred=len(w),
                trueHz=len(v) / 0.056,
                predHz=len(w) / 0.056,
                true_ms=(v[0] + 1) * 0.5 if len(v) else "",
                pred_ms=(w[0] + 1) * 0.5 if len(w) else "",
            )
        )
name = sys.argv[2]
write(name, allrows)
write(name + "-curves", curves)
if name == "nofit":
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), layout="constrained", sharey=True)
    for ax, c in zip(axes.flat, np.unique(ids)):
        g = sorted([v for v in curves if v["cell"] == c], key=lambda v: v["pA"])
        for k in ["trueHz", "predHz"]:
            ax.plot([v["pA"] for v in g], [v[k] for v in g], ".-", label=k)
        ax.set_title(c)
    axes[0, 0].legend()
    fig.supxlabel("Step (pA)")
    fig.supylabel("First 56 ms rate (Hz)")
    fig.savefig(P / "onsets.png", dpi=140)
out = []
for arm in sorted({v["model"] for v in allrows}):

    def vals(m, k):
        return np.array(
            [
                mean(
                    [{k: v[k]} for v in allrows if v["model"] == m and v["cell"] == c]
                )[k]
                for c in np.unique(ids)
            ]
        )

    for k in ("mV", "relative", "center_mV", "F05", "F1", "F2", "countMAE", "latMAE"):
        for diff in [False, True] if arm not in ("tune", "frozen") else [False]:
            v = vals(arm, k)
            if diff:
                v = vals("tune", k) - v
            v = v[np.isfinite(v)]
            lo, hi = (
                np.percentile(
                    np.random.default_rng(711).choice(v, (10000, len(v))).mean(1),
                    [2.5, 97.5],
                )
                if len(v)
                else (np.nan, np.nan)
            )
            out.append(
                dict(
                    method=("tune-" if diff else "") + arm,
                    metric=k,
                    cells=len(v),
                    estimate=v.mean() if len(v) else np.nan,
                    low=lo,
                    high=hi,
                )
            )
write(name + "-ci", out)
