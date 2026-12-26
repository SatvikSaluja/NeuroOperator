from bench import *
import stats12 as st
import csv

st.P = P
seeds = [11, 29, 67]
arms = ["solver", "gru", "hybrid", "random"]


def search(arm, s, i):
    rng = np.random.default_rng([s, i])
    hybrid = arm == "hybrid"
    neural = arm in ("gru", "hybrid")
    times = [1, 3, 10]
    counts = [] if arm == "gru" else [4, 16]
    top = []
    rows = []
    j = calls = total = 0
    then = time.perf_counter()

    def snapshot(label):
        if not top:
            raise RuntimeError("no candidate")
        z = np.array([a for _, a in top])
        rows.append(
            dict(
                cell=i,
                seed=s,
                arm=arm,
                budget=label,
                calls=calls,
                evals=total,
                elapsed=elapsed,
                na=z[0, 0],
                k=z[0, 1],
                widthNa=np.ptp(z[:, 0]),
                widthK=np.ptp(z[:, 1]),
                covers=int(((z.min(0) <= truth) & (truth <= z.max(0))).all()),
                objective=top[0][0],
            )
        )

    elapsed = 0
    while times or counts:
        if hybrid and neural and elapsed >= 0.5:
            initial = top[0][1]
            neural = False
            top = []
            j = 0
        if arm != "random" and j == 0:
            a = initial if hybrid and not neural else np.ones(2)
        elif arm == "random" or j < 4 or (j + 1) % 5 == 0:
            a = rng.uniform(0.85, 1.15, 2)
        else:
            a = np.clip(
                top[rng.integers(len(top))][1]
                + rng.normal(0, 0.04 if j % 2 else 0.01, 2),
                0.85,
                1.15,
            )
        yhat = forward(a, neural)
        loss = np.mean((yhat - y) ** 2)
        finish = time.perf_counter() - then
        while times and finish > times[0]:
            snapshot(f"{times.pop(0)}s")
        if finish > 30:
            break
        calls += int(not neural)
        j += 1
        total += 1
        top = sorted(top + [(loss, a)], key=lambda t: t[0])[:4]
        elapsed = time.perf_counter() - then
        if counts and calls == counts[0]:
            snapshot(f"{counts.pop(0)}calls")
    return rows


if "PART" in os.environ:
    part = int(os.environ["PART"])
    os.sched_setaffinity(0, {part * 2})
    from train import torch, guard

    sys.path.append(os.environ["SIM_SITE"])
    from horizon_sim import Cell, sim

    sim.T = 128
    cells = [Cell(0, "L5"), Cell(2, "L5")]
    x = np.zeros((2, 3, 128))
    x[:, 0, 16:112] = np.array([0.55, 1.1])[:, None]
    train = np.load("phase12/fit_inputs.npz")["x"][:, 5:7, 0] / 6 + 1
    torch.set_grad_enabled(False)

    def forward(a, neural=False):
        p = np.tile(np.r_[1.0, 1.0, a], (2, 1))
        return (
            m(features(x, p, 2)).numpy() * 30 - 65
            if neural
            else sim.solve(cells, x, p)[0]
        )

    for s in seeds:
        m = model(s)
        forward(np.ones(2), True)
        for i in range(part, 32, 4):
            truth = np.random.default_rng(915000 + i).uniform(0.85, 1.15, 2)
            assert np.min(np.max(abs(train - truth), 1)) > 1e-6
            y = forward(truth)
            for arm in np.random.default_rng([i, s]).permutation(arms):
                guard()
                file = f"cache/inv-{i}-{s}-{arm}.csv"
                if (P / file).exists():
                    continue
                rows = search(arm, s, i)
                for r in rows:
                    e = np.abs([r["na"], r["k"]] - truth)
                    v = forward([r["na"], r["k"]])
                    r.update(
                        trueNa=truth[0],
                        trueK=truth[1],
                        mae=e.mean(),
                        errNa=e[0],
                        errK=e[1],
                    )
                    z = st.stats(v, y, np.zeros(2))[0]
                    r.update(rmse=z[0], relative=z[1], den=z[2], hit=z[3], half=z[4])
                st.save(file, rows)
            print(s, i, flush=True)
else:
    import matplotlib.pyplot as plt

    raw = [r for f in sorted(C.glob("inv-*.csv")) for r in csv.DictReader(open(f))]
    st.save("inference_cases.csv", raw)
    summary = []
    pairs = []
    ix = np.random.default_rng(13).integers(32, size=(5000, 32))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for b in ["1s", "3s", "10s", "4calls", "16calls"]:
        allarms = {}
        for arm in arms:
            if arm == "gru" and b.endswith("calls"):
                continue
            r = sorted(
                [v for v in raw if v["budget"] == b and v["arm"] == arm],
                key=lambda z: (int(z["cell"]), int(z["seed"])),
            )
            assert len(r) == 96

            def field(k):
                return np.array([float(v[k]) for v in r]).reshape(32, 3)

            row = dict(budget=b, arm=arm)
            for k in [
                "mae",
                "errNa",
                "errK",
                "rmse",
                "relative",
                "widthNa",
                "widthK",
                "covers",
                "calls",
                "evals",
                "elapsed",
            ]:
                row[k] = field(k).mean()
            for k, h in [("F1", "hit"), ("F05", "half")]:
                row[k] = np.mean(field(h).sum(0) / field("den").sum(0))
            summary.append(row)
            allarms[arm] = np.stack([field(k).mean(1) for k in ["mae", "rmse"]], 1)
            if arm != "solver":
                d = allarms[arm] - allarms["solver"]
                lo, hi = np.quantile(d[ix].mean(1), [0.025, 0.975], axis=0)
                pairs.append(
                    dict(
                        budget=b,
                        arm=arm,
                        delta=d[:, 0].mean(),
                        low=lo[0],
                        high=hi[0],
                        rmse_delta=d[:, 1].mean(),
                        rmse_low=lo[1],
                        rmse_high=hi[1],
                    )
                )
    for a, k, ylabel in zip(
        ax, ["mae", "rmse"], ["Mean absolute gain error", "NEURON replay RMSE (mV)"]
    ):
        for arm in arms:
            a.plot(
                [1, 3, 10],
                [r[k] for r in summary if r["arm"] == arm][:3],
                "-o",
                label=arm,
            )
        a.set(xlabel="Budget per fit (seconds)", ylabel=ylabel, xticks=[1, 3, 10])
    ax[1].legend()
    fig.savefig(P / "inference.png", dpi=180)
    st.save("inference.csv", summary)
    st.save("inference_pairs.csv", pairs)
