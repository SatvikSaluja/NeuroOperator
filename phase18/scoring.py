from common18 import *
from passive import H
import pandas as pd
from functools import lru_cache


def match(a, b, tol):
    j = hit = 0
    for i in a:
        while j < len(b) and b[j] < i - tol:
            j += 1
        if j < len(b) and b[j] <= i + tol:
            hit += 1
            j += 1
    return hit


def stats(y, p):
    assert np.isfinite(p).all() and len(y) == len(p)
    a, b = spikes(y), spikes(p)
    mask = np.ones(len(y), bool)
    for i in a:
        mask[max(0, i - 4) : i + 11] = False
    e = y - p
    out = dict(
        rmse=np.sqrt(np.mean(e**2)),
        rel=np.linalg.norm(e - e.mean()) / max(1e-12, np.linalg.norm(y - y.mean())),
        sub=np.sqrt(np.mean(e[mask] ** 2)) if mask.any() else np.nan,
        count=len(a),
        pred=len(b),
        count_mae=abs(len(a) - len(b)),
        rate_mae=abs(len(a) - len(b)) * 2000 / len(y),
        rate_rel=abs(len(a) - len(b)) / len(a) if len(a) else np.nan,
        latency=abs(a[0] - b[0]) * 0.5 if len(a) * len(b) else np.nan,
        spike=int(len(a) > 0),
        adapt=int(len(a) >= 3 and a[-1] - a[-2] > 1.2 * (a[1] - a[0])),
        regime="silent"
        if not len(a)
        else "single"
        if len(a) == 1
        else "high"
        if len(a) * 2000 / len(y) >= 40
        else "low",
    )
    for tol in [0.5, 1, 2, 5]:
        tp = match(a, b, 2 * tol)
        out[f"f{tol}"] = 2 * tp / (len(a) + len(b)) if len(a) + len(b) else np.nan
        out[f"hit{tol}"] = tp
    return out


def score(family):
    for r, z in cells():
        a, y = z["a"], z["y"]
        d = r["donor"]
        out = C / f"{family}-score{d}.csv"
        if out.exists():
            continue
        rows = []
        with np.load(C / f"{family}{d}.npz") as f:
            for key in f.files:
                name, h = key.rsplit("_", 1)
                h = int(h)
                p = f[key]
                th = a[:3][y[:3, :h].max(1) >= 0]
                for j in [-2, -1]:
                    base = dict(
                        donor=d,
                        cell=r["cell"],
                        sweep=r["order"][j],
                        model=name,
                        fit=h // 2,
                        current=a[j],
                        near=int(abs(a[j] - min(th)) <= 0.05) if len(th) else -1,
                    )

                    def record(st, en, section):
                        rows.append(
                            dict(
                                **base,
                                end=en // 2,
                                section=section,
                                **stats(y[j, st:en], p[j, st:en]),
                            )
                        )

                    record(0, h, "within")
                    if name in ["double", "fitted"] and family == "passive":
                        for end in {
                            128: [512, 2048],
                            256: [1024],
                            512: [2048],
                            1024: [2016],
                        }.get(h, []):
                            record(h, end, "future")
                        if h == 2016:
                            record(2016, y.shape[1], "recovery")
                            record(0, y.shape[1], "full")
        write(out, rows)
    g = pd.concat(
        [pd.read_csv(C / f"{family}-score{r['donor']}.csv") for r, z in cells()],
        ignore_index=True,
    )
    if family == "passive":
        old = pd.read_csv("phase17/mouse.csv").query("model=='fitted'")
        a = g.query("fit==64 and section=='within' and model=='fitted'")
        q = old.merge(
            a, left_on=["i", "protocol"], right_on=["donor", "sweep"], validate="1:1"
        )
        assert len(q) == 126
        np.testing.assert_allclose(q.rmse_x, q.rmse_y, atol=1e-6, rtol=0)
        b = g[g.model == "fitted"]
    else:
        b = pd.read_csv(P / "passive_scores.csv").query(
            "model=='fitted' and section=='within'"
        )
    g.to_csv(P / f"{family}_scores.csv", index=False)
    summarize(g, b, family)


def summarize(g, b, family):
    rows = []
    cols = [
        "rmse",
        "rel",
        "sub",
        "count_mae",
        "rate_mae",
        "rate_rel",
        "latency",
        "f0.5",
        "f1",
        "f2",
        "f5",
    ]
    key = ["donor", "sweep", "fit", "end", "section"]
    g = g.merge(
        b[key + ["rmse"]].rename(columns={"rmse": "base"}), on=key, validate="m:1"
    )
    for (model, h, end, section), a in g.groupby(["model", "fit", "end", "section"]):
        for label, w in [
            ("all", a),
            ("silent", a[a.spike == 0]),
            ("spiking", a[a.spike == 1]),
        ]:
            if not len(w):
                continue
            t = w.groupby("donor")[cols + ["base"]].mean()
            delta = (t.rmse - t.base).values
            lo, hi = np.quantile(
                np.random.default_rng(18001).choice(delta, (10000, len(t))).mean(1),
                [0.025, 0.975],
            )
            pos = w.spike.astype(bool)
            pred = w.pred > 0
            tp = sum(pos & pred)
            ratio = lambda x, n: float(x) / n if n else np.nan
            rows.append(
                dict(
                    model=model,
                    fit=h,
                    end=end,
                    section=section,
                    group=label,
                    donors=len(t),
                    sweeps=len(w),
                    **t[cols].mean().to_dict(),
                    diff=delta.mean(),
                    lo=lo,
                    hi=hi,
                    precision=ratio(tp, pred.sum()),
                    recall=ratio(tp, pos.sum()),
                    occurrence_f1=ratio(2 * tp, pos.sum() + pred.sum()),
                    fpr=ratio(sum(pred & ~pos), sum(~pos)),
                    fnr=ratio(sum(~pred & pos), sum(pos)),
                    both_silent=sum(~pos & ~pred),
                    undefined_latency=w.latency.isna().sum(),
                )
            )
    write(P / f"{family}_summary.csv", rows)


if __name__ == "__main__":
    score(sys.argv[1])
