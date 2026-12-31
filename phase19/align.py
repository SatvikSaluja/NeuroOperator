from base19 import *
from collections import defaultdict
from itertools import combinations


def run():
    rows = []
    groups = []
    for r, z in data():
        by = defaultdict(list)
        for i, amp in enumerate(z["a"]):
            by[round(1000 * amp, 1)].append(i)
        for amp, ids in by.items():
            if len(ids) < 2:
                continue
            a = z["y"][ids, :128]
            T = [spikes(x) for x in a]
            include = all(len(v) for v in T) and len(ids) >= 3
            groups.append(
                dict(
                    donor=r["donor"],
                    kind=r["kind"],
                    pa=amp,
                    trials=len(a),
                    active=sum(len(v) > 0 for v in T),
                    duplicate_pairs=sum(
                        np.array_equal(x, y) for x, y in combinations(a, 2)
                    ),
                    eligible=int(include),
                )
            )
            if not include:
                continue
            for j, v in enumerate(a):
                trials = np.delete(a, j, 0)
                t = np.array([spikes(u)[0] for u in trials])
                offset = round(float(np.median(t))) - t
                shifted = np.stack(
                    [
                        np.interp(
                            np.arange(128) - k,
                            np.arange(128),
                            x,
                            left=x[:15].mean(),
                            right=x[:15].mean(),
                        )
                        for x, k in zip(trials, offset)
                    ]
                )
                for name, A in [
                    ("single", trials),
                    ("unaligned", trials.mean(0, keepdims=True)),
                    ("aligned", shifted.mean(0, keepdims=True)),
                ]:
                    events = [spikes(x) for x in A]
                    mse = np.mean((A - v) ** 2, 1)
                    scores = {
                        f"f{tol}": np.mean(
                            [
                                2 * match(T[j], b, tol * 2) / (len(T[j]) + len(b))
                                for b in events
                            ]
                        )
                        for tol in [0.5, 1, 2, 5]
                    }
                    rows.append(
                        dict(
                            donor=r["donor"],
                            kind=r["kind"],
                            sweep=r["order"][ids[j]],
                            region="wide" if np.ptp(t) >= 4 else "tight",
                            method=name,
                            others=len(t),
                            spread=np.ptp(t) / 2,
                            occ=np.mean([len(x) > 0 for x in events]),
                            rmse=np.sqrt(mse).mean(),
                            mse=mse.mean(),
                            rel=np.std(A - v, axis=1).mean() / v.std(),
                            **scores,
                        )
                    )
    write(P / "repeat_groups.csv", groups)
    if not rows:
        return
    write(P / "alignment.csv", rows)
    g = pd.DataFrame(rows).assign(all="all")
    out = []
    for key in ["all", "kind", "region"]:
        for level, a in g.groupby(key):
            b = a.groupby(["method", "donor"]).mean(numeric_only=True)
            for m in ["unaligned", "single", "aligned"]:
                v = b.loc[m]
                ref = b.loc["unaligned"]
                r = dict(
                    by=key, level=level, method=m, donors=len(v), queries=len(a) // 3
                )
                for metric in ["occ", "rmse", "rel", "mse", "f0.5", "f1", "f2", "f5"]:
                    diff = v[metric] - ref[metric]
                    lo, hi = ci(diff)
                    r.update(
                        {
                            metric: v[metric].mean(),
                            metric + "_diff": diff.mean(),
                            metric + "_lo": lo,
                            metric + "_hi": hi,
                        }
                    )
                out.append(r)
    write(P / "alignment_summary.csv", out)


if __name__ == "__main__":
    run()
