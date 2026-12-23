from cell import *
from scipy.stats import spearmanr

test = dataset("L5", "test")
d = stack("L5test", 24)
y = np.vstack(d["y"])
sp = spikes(y)


def category(r):
    isi = np.diff(np.where(r)[0])
    if not r.any():
        return "silent"
    if any(isi <= 20):
        return "burst"
    if len(isi) >= 2 and isi[-1] > 1.2 * isi[0]:
        return "adapt"
    return "regular"


labels = np.array(list(map(category, sp)))
rows = []
groups = []
comparisons = []
preds = {}
reg = []
threshold = []


@torch.no_grad()
def prediction(arm, batch):
    return np.stack(
        [forward(load(arm, s).eval(), arm, batch)[0].numpy() * 30 - 65 for s in seeds]
    )


def fci(a, y):
    n = spikes(y).sum(1)
    hits = []
    counts = []
    for v in a:
        pairs = [metrics(q[None], b[None]) for q, b in zip(v, y)]
        hits.append(
            [
                0 if not np.isfinite(m["F1"]) else m["F1"] * (m["obs"] + m["pred"])
                for m in pairs
            ]
        )
        counts.append(spikes(v).sum(1) + n)
    idx = np.random.default_rng(803).integers(24, size=(2000, 24))
    den = np.array(counts)[:, idx].sum(-1)
    with np.errstate(invalid="ignore"):
        r = np.array(hits)[:, idx].sum(-1) / den
    if not np.isfinite(r).any():
        return np.nan, np.nan
    return np.nanpercentile(
        np.nanmean(r[:, np.isfinite(r).any(0)], axis=0), [2.5, 97.5]
    )


for arm in arms[:5] if sys.argv[-1] == "curve" else arms:
    check()
    a = prediction(arm, test)
    preds[arm] = a
    for s, v in zip(seeds, a):
        rows.append(dict(arm=arm, seed=s, **score(v, y)))
    ref = {"tag": "mixed", "wide": "scratch", "short": "scratch"}.get(
        arm, "frozen" if arm in arms[:5] else "adapt"
    )
    e = err(a, y).reshape(3, 24, 4).mean((0, 2))
    b = err(preds[ref], y).reshape(3, 24, 4).mean((0, 2))
    idx = np.random.default_rng(803).integers(24, size=(2000, 24))
    ratio = 1 - e[idx].mean(1) / b[idx].mean(1)
    comparisons.append(
        dict(
            arm=arm,
            baseline=ref,
            **mean([score(v, y) for v in a]),
            delta=ci(e - b)[0],
            low=ci(e - b)[1],
            high=ci(e - b)[2],
            reduction=1 - e.mean() / b.mean(),
            rlo=np.percentile(ratio, 2.5),
            rhi=np.percentile(ratio, 97.5),
        )
    )
    if arm in ["adapt", "frozen"]:
        for k in ["regular", "burst", "adapt", "silent"]:
            mask = labels == k
            groups.append(
                dict(
                    arm=arm,
                    pattern=k,
                    n=sum(mask),
                    share=((a[:, mask] - y[mask]) ** 2).sum() / ((a - y) ** 2).sum(),
                    mV=err(a[:, mask], y[mask]).mean() if mask.any() else np.nan,
                    relative=mean([score(v[mask], y[mask]) for v in a])["relative"]
                    if mask.any()
                    else np.nan,
                )
            )
        sd = np.vstack(d["z"])[:, 0].std(-1)
        X = np.column_stack(
            [np.ones(len(y)), sp.sum(-1), np.tile(np.eye(4)[:, :3], (24, 1)), sd]
        )
        for s, v in zip(seeds, a):
            e = err(v, y)
            reg.append(
                dict(
                    arm=arm,
                    seed=s,
                    slope=np.linalg.lstsq(X, e, rcond=None)[0][-1],
                    rho=spearmanr(sd, e).statistic,
                )
            )
    if arm in ["adapt", "frozen", "time", "count", "oracle"]:
        data = stack("th", 24)
        for j, k in enumerate([0.90, 0.98, 1.02, 1.10, 1.50]):
            x = np.zeros((24, 3, 128))
            x[:, 0, 12:112] = data["threshold"][:, None] * k
            target = data["y"][:, j]
            v = prediction(
                arm,
                (
                    features(x, data["p"]),
                    torch.FloatTensor((target + 65) / 30),
                    None,
                    None,
                ),
            )
            lo, hi = fci(v, target)
            st = summary(arm, v, target)
            r = ci(
                [
                    mean([score(z[None], q[None]) for z in vv])["relative"]
                    for q, vv in zip(target, v.transpose(1, 0, 2))
                ]
            )
            threshold.append(
                dict(level=k, **st, F1low=lo, F1high=hi, relLow=r[1], relHigh=r[2])
            )
if sys.argv[-1] == "curve":
    write("coverage", comparisons)
else:
    write("interventions", comparisons)
    write("cell_seeds", rows)
    write("patterns", groups)
    write("regression", reg)
    write("onset", threshold)
if sys.argv[-1] != "curve":
    pairs = []
    for a, b in [
        ("dend", "soma"),
        ("short", "scratch"),
        ("tag", "mixed"),
        ("count", "time"),
    ]:
        x = err(preds[a], y) - err(preds[b], y)
        delta, lo, hi = ci(x.reshape(3, 24, 4).mean((0, 2)))
        pairs.append(dict(method=a, control=b, delta=delta, low=lo, high=hi))
    write("cell_pairs", pairs)
