from windows9 import write, P, guard
import csv, numpy as np

guard()
read = lambda k: list(csv.DictReader(open(P / (k + ".csv"))))
rows = read("scores")
groups = sorted(set(r["group"] for r in rows))


def avg(values):
    a = np.asarray(values, float)
    return np.nanmean(a) if np.isfinite(a).any() else np.nan


res = []
pairs = []
rng = np.random.default_rng(915)
for group in groups:
    g = [r for r in rows if r["group"] == group]
    for tag in sorted(set(r["protocol"] for r in g)):
        for w in ["full", "post"]:
            values = {}
            for arm in ("rest", "fixed", "frozen", "offset"):
                q = [
                    r
                    for r in g
                    if r["protocol"] == tag and r["arm"] == arm and r["window"] == w
                ]
                ids = sorted(set(r["cell"] for r in q))
                fields = ["mV", "relative", "F1", "countMAE", "obs", "pred", "n"]
                data = {
                    k: np.array([avg([r[k] for r in q if r["cell"] == i]) for i in ids])
                    for k in fields
                }
                values[arm] = data
                res.append(
                    dict(
                        group=group,
                        protocol=tag,
                        window=w,
                        arm=arm,
                        cells=len(ids),
                        traces=int(sum(data["n"])),
                        evaluable_F1=int(np.isfinite(data["F1"]).sum()),
                        **{k: avg(data[k]) for k in fields[:-3]},
                        observed=sum(data["obs"]),
                        predicted=sum(data["pred"]),
                    )
                )
            if tag == "Long Square" and w == "full" and group != "DANDI35":
                for k in ["mV", "relative"]:
                    d = values["frozen"][k] - values["rest"][k]
                    d = d[np.isfinite(d)]
                    lo, hi = (
                        np.quantile(
                            rng.choice(d, (10000, len(d))).mean(1),
                            [0.05 / 24, 1 - 0.05 / 24],
                        )
                        if len(d) >= 6
                        else (np.nan, np.nan)
                    )
                    pairs.append(
                        dict(
                            group=group,
                            metric=k,
                            donors=len(d),
                            delta=avg(d),
                            low=lo,
                            high=hi,
                        )
                    )
write("summary", res)
write("pairs", pairs)
out = []
for group in groups:
    q = [r for r in read("counts") if r["group"] == group]
    ids = sorted(set(r["cell"] for r in q))
    for model in ("interpolate", "constant", "zero"):
        err = [
            avg([abs(float(r[model]) - float(r["count"])) for r in q if r["cell"] == i])
            for i in ids
        ]
        out.append(
            dict(
                group=group,
                model=model,
                cells=len(ids),
                levels=len(q),
                extrapolated=sum(int(r["extrapolated"]) for r in q),
                MAE=avg(err),
            )
        )
write("count_summary", out)
