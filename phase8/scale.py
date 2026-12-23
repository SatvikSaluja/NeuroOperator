from network import *
import matplotlib.pyplot as plt

torch.set_grad_enabled(False)
setup = {
    (r["method"], int(r["seed"])): float(r["training_s"]) + float(r["generation_s"])
    for r in csv.DictReader(open(R / "stress-v1/setup.csv"))
}
nets = {(arm, s): model(arm, s) for arm in ("direct", "frozen") for s in seeds}
rows = []
paired = []
sizes = [16, 32, 64, 128]
for n in sizes:
    d = stack(f"scale{n}-", 6)
    y = d["80"]
    pred = {k: d[k] for k in ["10", "20", "40", "80"]}
    times = {k: d["t" + k] for k in pred}
    for arm, s in nets:
        f = C / f"time{n}{arm}{s}.npz"
        if not f.exists():
            out = []
            tim = []
            for i in [0, *range(6)]:
                x, p, m = [d[k][i : i + 1] for k in ("x", "p", "m")]
                t = time.perf_counter()
                v = (
                    (
                        nets[arm, s](pack(x, p, torch.float64), torch.as_tensor(m)) * 30
                        - 65
                    ).numpy()
                    if arm == "direct"
                    else forecast(nets[arm, s], x, p, m)
                )
                tim.append(time.perf_counter() - t)
                out.append(v[0])
            save(f, lambda w: np.savez(w, a=out[1:], t=tim[1:]))
        r = np.load(f)
        pred[arm, s] = r["a"]
        times[arm, s] = r["t"]
    ensemble = np.array([pred["frozen", s] for s in seeds])
    high = np.sqrt(ensemble.var(0).mean((1, 2))) >= float(
        Path("phase7/cutoff.txt").read_text()
    )
    for s in seeds:
        pred["hybrid", s] = np.where(high[:, None, None], d["40"], pred["frozen", s])
        times["hybrid", s] = (
            sum(times["frozen", s0] for s0 in seeds) + high * times["40"]
        )
    for k, a in pred.items():
        arm, s = k if isinstance(k, tuple) else (k, 0)
        cost = (
            sum(setup["frozen", ss] for ss in seeds)
            if arm == "hybrid"
            else setup.get(k, 0)
        )
        dt = times[k].mean()

        def be(b):
            diff = times[b].mean() - dt
            return int(np.ceil(cost / diff)) if diff > 0 else "never"

        rows.append(
            dict(
                n=n,
                arm=arm,
                seed=s,
                **score(a, y),
                ms=dt * 1000,
                setup=cost,
                at10k=dt * 1000 + cost / 10,
                at100k=dt * 1000 + cost / 100,
                break10=be("10"),
                break20=be("20"),
                break40=be("40"),
                break80=be("80"),
                fallback=int(high.sum()) if arm == "hybrid" else 0,
            )
        )
    for arm in ["frozen", "direct", "hybrid"]:
        for k in ["10", "20", "40"]:
            e, l, h = ci(
                np.mean([err(pred[arm, s], y) for s in seeds], 0).mean(1)
                - err(pred[k], y).mean(1)
            )
            paired.append(dict(n=n, arm=arm, control=k, delta=e, low=l, high=h))
write("cost", rows)
write("cost_pairs", paired)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for arm in ["10", "20", "40", "80", "direct", "frozen", "hybrid"]:
    v = np.array(
        [
            [
                np.mean([r[k] for r in rows if r["arm"] == arm and r["n"] == n])
                for k in ["mV", "ms"]
            ]
            for n in sizes
        ]
    )
    for ax, k, label in zip(axes, [0, 1], ["RMSE (mV)", "Wall time (ms)"]):
        ax.plot(sizes, v[:, k], "o-", label=arm)
        ax.set(xlabel="Cells", ylabel=label)
    axes[2].plot(v[:, 1], v[:, 0], "o-", label=arm)
axes[1].set_yscale("log")
axes[2].set(xlabel="Wall time (ms)", xscale="log", ylabel="RMSE (mV)")
axes[2].legend(fontsize=7)
fig.savefig(P / "cost.png", dpi=150)
