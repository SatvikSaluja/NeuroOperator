"""Only action feasibility changes. Neither the design nor estimate reads truth."""

from budget import *
from feedback import sim
import pandas as pd


def verify(W, Y, J):
    records = pd.read_csv(P / "budget-hh.csv").query("split=='id'")
    assert len(records) == 384
    for i, g in records.groupby("i"):
        guard()
        a, b = params("hh", i)
        z = dict(np.load(C / f"hh-{i}.npz"))
        obs = observations("hh", i, z)
        G = info("hh", predict(i, W, Y, J)[1][:, :32])
        B, V = basis(z["F"])
        for row in g.itertuples():
            p, events, remaining, *_ = allocate(a, z, obs, B, G, row.policy, 1.0)
            assert " ".join(events) == row.actions and remaining == 16 - 4 * row.spent
            np.testing.assert_allclose(
                [abs(p - b).mean(), np.sqrt(((p - b) ** 2).mean())],
                [row.mae, row.rmse],
                atol=1e-12,
                rtol=0,
            )
    print("384 matching action sequences and errors", flush=True)


def trial(i, a, b, W, J):
    f = C / f"reserve-{i}.csv"
    if f.exists():
        return
    guard()
    ids = range(33)
    y = sim(a, ids)
    obs = sim(b, ids) + np.random.default_rng(16800000 + i).normal(size=(130, 128))[:33]
    slopes = np.stack(
        [(sim(a + h, ids) - sim(a - h, ids)) / 0.002 for h in 0.001 * np.eye(3)],
        axis=-1,
    )
    z = dict(y=y, J=slopes, F=info("hh", slopes))
    B, V = basis(z["F"])
    pred = (W[:, i] @ J.reshape(64, -1)).reshape(5, *J.shape[1:])
    G = info("hh", pred[:, :32])
    rows = []
    for arm in ["adapt", "fixed", "measure", "reserve"]:
        p, events, left, used, checks, _ = allocate(a, z, obs, B, G, arm, 1.0)
        last = len(events) - events[::-1].index("update") if "update" in events else 0
        costs = dict(measure=4, verify=1, refresh=2, update=1)
        tail = sum(costs[e] for e in events[last:]) / 4
        assert sum(costs[e] for e in events) == 16 - left
        err = p - b
        rows.append(
            dict(
                i=i,
                arm=arm,
                mae=abs(err).mean(),
                parameter_rmse=np.sqrt(err @ err / 3),
                weak=np.linalg.norm(err @ V),
                cost=(16 - left) / 4,
                tail=tail,
                actions=" ".join(events),
                selected=" ".join(map(str, used)),
                checks=" ".join(map(str, checks)),
                **metrics(sim(b, [-1]), sim(p, [-1]), 0.5, True),
            )
        )
    write(f, rows)


def main():
    W, Y, J = setup("hh")
    verify(W, Y, J)
    dev = np.stack([params("hh", j)[0] for j in range(64)])
    q = []
    for i in range(128):
        rng = np.random.default_rng(16700000 + i)
        a = rng.uniform(0.2, 0.8, 3)
        q.append((a, a + rng.uniform(-0.025, 0.025, 3)))
    x = np.stack([a for a, b in q])
    weights = np.stack(
        [
            ExtraTreesRegressor(n_estimators=16, bootstrap=True, random_state=s)
            .fit(dev, np.eye(64))
            .predict(x)
            for s in seeds
        ]
    )
    for i, (a, b) in enumerate(q):
        trial(i, a, b, weights, J)
    g = pd.concat([pd.read_csv(C / f"reserve-{i}.csv") for i in range(128)])
    assert len(g) == 512 and not g.duplicated(["i", "arm"]).any()
    g.to_csv(P / "reserve.csv", index=False)
    cols = [
        "mae",
        "parameter_rmse",
        "weak",
        "rmse",
        "rel",
        "f1_1",
        "f1_0.5",
        "cost",
        "tail",
    ]
    g.groupby("arm")[cols].mean().to_csv(P / "reserve_means.csv")
    rows = []
    for metric in cols:
        a = g.pivot(index="i", columns="arm", values=metric)
        for ref in ["adapt", "fixed", "measure"]:
            d = (a.reserve - a[ref]).dropna()
            delta, lo, hi = ci(d.to_numpy())
            rows.append(
                dict(
                    metric=metric,
                    ref=ref,
                    n=len(d),
                    delta=delta,
                    lo=lo,
                    hi=hi,
                    lower=int((d < 0).sum()),
                    higher=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                )
            )
    write(P / "reserve_diff.csv", rows)


if __name__ == "__main__":
    main()
