from oracle import *
import matplotlib.pyplot as plt


def entry(d, **kw):
    lo, hi = ci(d)
    return dict(**kw, n_donor=len(d), delta=d.mean(), lo=lo, hi=hi)


rows = []
cost = []
nat = []
for ms, g in pd.read_csv(out / "native.csv").groupby("ms"):
    w = g.groupby("donor").mean(numeric_only=True)
    nat.append(
        entry(
            w.delta,
            ms=ms,
            occ=2 * w.hit.mean() / w.labels.mean(),
            **w.drop(columns=["delta", "ms"]).mean().to_dict(),
        )
    )
write(out / "native_summary.csv", nat)
for s in ["evaluation", "replicate"]:
    f = np.load(C / f"pred-{s}-multi.npz")
    lib = split()["evaluation"] if s == "evaluation" else readlib(s)
    ad = controls(lib)[2]
    for i, meta in enumerate(ids(lib)):
        z = lib[i // 2][1]
        y = f["y"][i]
        v = f["v"][i]
        ev = decode(*[f[k][i] for k in ["prob", "cnt", "density"]])
        p = hybrid(v, ev, z["a"][i % 2 - 2], z["a"][:3], z["y"][:3, :128], ad[i])
        a, b = len(spikes(y)), len(spikes(p))
        group = (
            ("silent" if not a else "omitted")
            if not b
            else ("false" if not a else "equal" if a == b else "mismatch")
        )
        power = np.mean((p - v) ** 2)
        gain = 2 * np.mean((p - v) * (y - v))
        cost.append(
            dict(
                **meta, scope=s, group=group, power=power, gain=gain, delta=power - gain
            )
        )
    g = pd.read_csv(out / "prob_raw.csv").query("scope==@s").copy()
    g["loss"] = (g.prob - (g.observed > 0).astype(float)) ** 2
    w = g.groupby(["donor", "model"]).loss.mean().unstack()
    for m in ["prevalence", "hazard", "logistic"]:
        rows.append(
            entry(w.multi - w[m], scope=s, metric="Brier", comparison="multi-" + m)
        )
df = pd.DataFrame(cost)
assert (df.delta > 0).sum() == 61 and (df.delta == 0).sum() == 65
write(out / "insertion.csv", cost)
for (s, k), g in df.groupby(["scope", "group"]):
    w = g.groupby("donor").mean(numeric_only=True)
    rows.append(
        entry(
            w.delta,
            scope=s,
            metric="MSE",
            comparison=k,
            n=len(g),
            power=w.power.mean(),
            gain=w.gain.mean(),
        )
    )
g = pd.read_csv(out / "loo.csv")
w = (
    g.groupby(["method", "donor", "pA"])
    .mse.mean()
    .groupby(level=[0, 1])
    .mean()
    .unstack(0)
)
for m in ["weighted", "state"]:
    rows.append(
        entry(w[m] - w["mean"], scope="repeat", metric="MSE", comparison=m + "-mean")
    )
write(out / "checks.csv", rows)
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
o = pd.read_csv(out / "oracle.csv").query("subset=='all'")
for i, (s, c) in enumerate([("evaluation", "#14605d"), ("replicate", "#993d26")]):
    u = o[o.scope == s]
    v = u.iloc[4:]
    for z, l, color in [(v, "2 kHz", c)] + (
        [] if i == 0 else [(pd.DataFrame(nat), "50 kHz", "#3256aa")]
    ):
        x = [0, 0.1, 0.25, 0.5, 1, 2, 5, 10]
        ax[i].plot(x, z.delta, "o-", color=color, label=l, ms=4)
        ax[i].fill_between(x, z.lo.to_numpy(), z.hi.to_numpy(), alpha=0.12, color=color)
    ax[i].axhline(0, color="0.25", lw=0.8, ls="--")
    ax[i].set(
        xscale="symlog",
        title=["Mouse · 46 donors", "Human · 17 subjects"][i],
        xlabel="Absolute timing shift (ms)",
        xticks=[0, 0.25, 0.5, 1, 2, 5, 10],
        xticklabels=["0", ".25", ".5", "1", "2", "5", "10"],
    )
    ax[i].set_xscale("symlog", linthresh=0.25)
    ax[i].set_xticks(
        [0, 0.25, 0.5, 1, 2, 5, 10], ["0", ".25", ".5", "1", "2", "5", "10"]
    )
    ax[i].legend(frameon=False)
    ax[i].spines[["right", "top"]].set_visible(False)
ax[0].set_ylabel("MSE change vs no insertion (mV²)")
fig.savefig(out / "timing.png", dpi=200)
