from bench import *
import stats12 as st, csv
import matplotlib.pyplot as plt

st.P = P
fit = np.mean([np.load(P / "synthetic.npz")[f"{s}_seconds"] for s in [11, 29, 67]])
rows = []
cost = []
raw = []
fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
for i, n in enumerate((1, 8)):
    gen = 6144 * np.median(np.load(C / f"s-{n}-64-0.025.npz")["times"])
    for j, l in enumerate((64, 256, 512)):
        ax = axs[i, j]
        y = np.load(C / f"s-1-{l}-0.025.npz")["v"]
        sol = []
        for k in ["0.025", "0.05", "0.1", "0.2", "cv1e-3", "cv1e-5", 1, 4, 16, 64, 256]:
            g = isinstance(k, int)
            a = []
            ts = []
            for s in ([11, 29, 67] if g else [0]):
                z = np.load(
                    C / (f"g-{n}-{l}-{k}-{s}.npz" if g else f"s-{n}-{l}-{k}.npz")
                )
                a.append(st.stats(z["v"], y, np.arange(8)))
                ts.extend(z["times"])
                raw.append(
                    dict(
                        cpus=n,
                        length=l,
                        method=k,
                        seed=s,
                        **{f"sec{r}": t for r, t in enumerate(z["times"])},
                    )
                )
            lo, t, hi = np.quantile(ts, [0.25, 0.5, 0.75])
            m = st.estimates(a)[0]
            name = f"GRU {k}" if g else k
            rows.append(
                dict(
                    cpus=n,
                    length=l,
                    method=name,
                    seconds=t,
                    q25=lo,
                    q75=hi,
                    **dict(zip(st.keys, m)),
                )
            )
            if g:
                speed, setting = min((v, h) for e, v, h in sol if e <= m[0])
                cost.append(
                    dict(
                        cpus=n,
                        length=l,
                        batch=k,
                        solver=setting,
                        solver_s=speed,
                        gru_s=t,
                        speedup=speed / t,
                        fit_s=fit,
                        estimated_generation_s=gen,
                        break_even=(
                            np.ceil((fit + gen) / (speed - t)) if t < speed else "never"
                        ),
                    )
                )
            else:
                sol.append((m[0], t, k))
            ax.errorbar(
                t * 1000,
                max(0.1, m[0]),
                xerr=[[1000 * (t - lo)], [1000 * (hi - t)]],
                marker="o" if g else "s",
                ms=5,
                label=name,
                color=plt.get_cmap("tab20")(len(rows) % 11 * 1),
            )
        ax.set(
            xscale="log",
            yscale="log",
            title=f"{l} ms · {n} logical CPU" + ("s" if n > 1 else ""),
        )
        if not i and not j:
            ax.legend(fontsize=7, ncol=2, loc="lower left")
fig.supxlabel("Wall time per trace (ms) · bars span interquartile range")
fig.supylabel("Mean trace RMSE (mV) · 0 shown at 0.1")
fig.savefig(P / "frontier.png", dpi=180)
for name, r in [("frontier", rows), ("breakeven", cost), ("timings", raw)]:
    st.save(name + ".csv", r)
