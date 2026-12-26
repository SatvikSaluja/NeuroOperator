import sys, pickle
sys.path.insert(0,'phase13')
from bench import *
kind=os.environ['KIND']
P=Path("phase14")
C=P/'cache'/kind
C.mkdir(parents=True,exist_ok=True)
limit=[60,300,900,3600] if kind=="long" else [10]
low,high=(.75,1.25) if kind=="outside" else (.85,1.15)
tag=3 if kind=='basket' else 2
import stats12 as st
import csv

st.P = P
seeds = [11, 29, 67]
arms = ["solver", "gru", "hybrid", "random"]


def search(arm, s, i):
    rng = np.random.default_rng([s, i])
    hybrid = arm == "hybrid"
    neural = arm in ("gru", "hybrid")
    times = limit.copy()
    counts=[]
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
    ck=C/f'{i}-{s}-{arm}.pkl'
    if ck.exists():
        state,hybrid,neural,times,top,rows,j,calls,total,elapsed=pickle.load(ck.open('rb'))
        rng.bit_generator.state=state
    then=time.perf_counter()-elapsed
    check=elapsed
    while times:
        if elapsed-check>=30:
            with ck.with_suffix('.tmp').open('wb') as f:
                pickle.dump((rng.bit_generator.state,hybrid,neural,times,top,rows,j,calls,total,elapsed),f)
            ck.with_suffix('.tmp').replace(ck)
            guard()
            check=elapsed
        if hybrid and neural and elapsed >= 0.5:
            initial = top[0][1]
            neural = False
            top = []
            j = 0
        if arm != "random" and j == 0:
            a = initial if hybrid and not neural else np.ones(2)
        elif arm == "random" or j < 4 or (j + 1) % 5 == 0:
            a = rng.uniform(low, high, 2)
        else:
            a = np.clip(
                top[rng.integers(len(top))][1]
                + rng.normal(0, 0.04 if j % 2 else 0.01, 2),
                low,high,
            )
        yhat = forward(a, neural)
        loss = np.mean((yhat - y) ** 2)
        finish = time.perf_counter() - then
        while times and finish > times[0]:
            snapshot(f"{times.pop(0)}s")
        if not times:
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
    os.sched_setaffinity(0, {part})
    from train import torch, guard

    sys.path.append(os.environ["SIM_SITE"])
    from horizon_sim import Cell, sim

    sim.T = 128
    cells = [Cell(tag%2, "L5"), Cell(2+tag%2, "L5")]
    x = np.zeros((2, 3, 128))
    x[:, 0, 16:112] = np.array([0.55, 1.1])[:, None]
    train = np.load("phase12/fit_inputs.npz")["x"][:, 5:7, 0] / 6 + 1
    torch.set_grad_enabled(False)

    def forward(a, neural=False):
        p = np.tile(np.r_[1.0, 1.0, a], (2, 1))
        return (
            m(features(x, p, tag)).numpy() * 30 - 65
            if neural
            else sim.solve(cells, x, p)[0]
        )

    for s in seeds:
        m = model(s)
        forward(np.ones(2), True)
        for i in range(part,32,8):
            truth = np.random.default_rng(915000 + i).uniform(low, high, 2)
            if kind=='outside':
                rng=np.random.default_rng(925000+i)
                truth=np.where(rng.random(2)<.5,rng.uniform(.75,.84,2),rng.uniform(1.16,1.25,2))
            if kind=='basket':truth=np.random.default_rng(926000+i).uniform(.85,1.15,2)
            assert np.min(np.max(abs(train - truth), 1)) > 1e-6
            y = forward(truth)
            for arm in np.random.default_rng([i, s]).permutation(arms):
                guard()
                file = f"cache/{kind}/inv-{i}-{s}-{arm}.csv"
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
    st.save(kind+"-inference_cases.csv", raw)
    summary = []
    pairs = []
    ix = np.random.default_rng(13).integers(32, size=(5000, 32))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for b in [str(v)+"s" for v in limit]:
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
                adj=np.quantile(d[ix].mean(1)[:,0],[1/120,119/120])
                pairs.append(
                    dict(
                        budget=b,
                        arm=arm,
                        delta=d[:, 0].mean(),adjusted_low=adj[0],adjusted_high=adj[1],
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
                limit,
                [r[k] for r in summary if r["arm"] == arm][:len(limit)],
                "-o",
                label=arm,
            )
        a.set(xlabel="Budget per fit (seconds)", ylabel=ylabel, xticks=limit)
    ax[1].legend()
    fig.savefig(P / (kind+"-inference.png"), dpi=180)
    st.save(kind+"-inference.csv", summary)
    st.save(kind+"-inference_pairs.csv", pairs)
