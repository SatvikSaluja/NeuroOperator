from bench import *
import stats12 as st
import matplotlib.pyplot as plt

st.P = P
rows = []
raw = []
y = np.vstack([data(t)[2] for t in range(3)])
fig, ax = plt.subplots(figsize=(7, 3.6))
for b in [1, 8, 32]:
    for name, seeds in [("NEURON", [0]), ("GRU", [11, 29, 67])]:
        times = []
        arr = []
        for s in seeds:
            vs = []
            for t in range(3):
                d = np.load(C / f"{t}-{b}-{s}.npz")
                times.append(np.median(d["times"]) * 1000)
                raw.append(
                    dict(
                        batch=b,
                        seed=s,
                        type=t,
                        **dict(zip(["sec1", "sec2", "sec3"], d["times"])),
                    )
                )
                vs.append(d["v"])
            arr.append(st.stats(np.vstack(vs), y, np.tile(np.arange(8).repeat(4), 3)))
        ms = np.mean(times)
        if not s:
            base = ms
        a = st.estimates(arr)[0]
        rows.append(
            dict(model=name, batch=b, ms=ms, speedup=base / ms, **dict(zip(st.keys, a)))
        )
        ax.scatter(ms, a[0], s=55, color="#007772" if s else "#ad4321")
        ax.annotate(
            f"{name} ×{b}",
            (ms, a[0]),
            xytext=(0, -17 if s else 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
ax.set(
    xscale="log",
    xlabel="Wall time per trace (ms, log scale)",
    ylabel="Mean voltage RMSE (mV)",
    title="Single CPU thread · 96 simulated traces · labels show batch size",
)
ax.margins(0.15, 0.22)
fig.tight_layout()
fig.savefig(P / "speed.png", dpi=180)
st.save("speed.csv", rows)
st.save("times.csv", raw)
