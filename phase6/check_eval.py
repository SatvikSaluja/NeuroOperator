import csv
import base, fit, stress_model as sm
from base import cfg, run, np, guard, save, path
from fit import torch
from evaluate import scores
import matplotlib.pyplot as plt

rng = np.random.default_rng(933086)
n = cfg["splits"]["pair"]
idx = rng.integers(n, size=(10000, n))
rows = []
case = {}


def ci(a):
    return [a.mean(), *np.percentile(a[idx].mean(1), [2.5, 97.5])]


@torch.no_grad()
def evaluate(group):
    if group == "duration":
        base.T = fit.T = sm.T = 512
    ds = [dict(np.load(path(group + "16", i))) for i in range(n)]
    d = {k: np.stack([r[k] for r in ds]) for k in ds[0]}
    if group == "deep":
        for i in range(n):
            with np.load(path("shallow16", i)) as f:
                for k in d:
                    if k.endswith("_m") or k in ["x", "p"]:
                        np.testing.assert_array_equal(f[k], d[k][i])
    for k in [key for key in d if key + "_m" in d]:
        modes = ["online"]
        if group != "duration" and not k.isdigit():
            modes += ["oracle"]
        if group == "shallow" and k == "sparse":
            modes += ["disconnect", "neutral", "noext", "nonevents"]
        for mode in modes:
            guard()
            x, p, m, y = [d[key].copy() for key in ("x", k + "_p", k + "_m", k)]
            if mode in ["disconnect", "nonevents"]:
                m.fill(0)
            if mode == "neutral":
                p.fill(1)
            if mode in ["noext", "nonevents"]:
                x[:, :, 1:] = 0
            z = (
                sm.imposed(x, p, y, m, dtype=torch.float64)
                if mode == "oracle"
                else sm.pack(x, p, torch.float64)
            )
            if group == "duration":
                z[:, :, 7] = torch.linspace(0, 1, 128, dtype=z.dtype).repeat(4)
            preds = []
            for seed in cfg["seeds"]:
                f = sm.models / f"{group}-{k}-{mode}-{seed}.npz"
                if not f.exists():
                    net = sm.get("frozen", seed)
                    a = (
                        (sm.component(net, z) * 30 - 65).numpy()
                        if mode == "oracle"
                        else sm.rollout(net, z, p, m, check=True)
                    )
                    assert np.isfinite(a).all()
                    save(f, lambda w: np.savez_compressed(w, a=a))
                preds.append(np.load(f)["a"])
            for t in range(0, sm.T, 128):
                a = np.stack(preds)[..., t : t + 128]
                b = y[..., t : t + 128]
                err = np.sqrt(((a - b) ** 2).mean(-1)).mean(0)
                case[group, k, mode, t] = err

                # Suppress false crossings for spikes already positive at the window boundary.
                def window(v):
                    z = v[..., t : t + 128].copy()
                    if t:
                        # Score actual crossing indicators so suppressing the first sample cannot create another event.
                        z = np.where(sm.crossings(v)[..., t : t + 128], 1.0, -65.0)
                    return z.reshape(-1, 128)

                met = [scores(window(v), window(y)) for v in preds]
                rows.append(
                    [
                        group,
                        k,
                        mode,
                        t // 2,
                        *ci(err.mean(1)),
                        err[:, ::2].mean(),
                        err[:, 1::2].mean(),
                        np.mean([v["f1"] for v in met]),
                        a.min(),
                        a.max(),
                    ]
                )
    print(group, flush=True)


for g in ["shallow", "deep", "duration"]:
    evaluate(g)
with (run / "summary.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("group,graph,mode,start_ms,mean,low,high,E,I,F1,min,max".split(","))
    w.writerows(rows)


def e(g, k):
    return case[g, k, "online", 0][:, ::2].mean(1)


delta = np.mean(
    [e("deep", k) - e("shallow", k) for k in ("ring", "rewired", "sparse")], 0
)
np.savetxt(run / "primary.csv", [ci(delta)], delimiter=",", header="delta_E,low,high")
r = np.array([row[4:7] for row in rows if row[1].isdigit()])
plt.errorbar(
    np.arange(10, 31, 5), r[:, 0], yerr=abs(r[:, 1:].T - r[:, 0]), fmt="o-", capsize=4
)
plt.axvline(15, ls="--", label="Training limit")
plt.xlabel("Absolute gain displacement from unity (%)")
plt.ylabel("Mean cell RMSE (mV)")
plt.legend()
plt.savefig(run / "extrapolate.png", dpi=160)
