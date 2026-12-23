from common import C, P, np, seeds, torch, write, sys, spikes, match, save
from screen import archive, load, result, errors
from stress_model import get, rollout, pack
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

rows = []


def predict(label, x, p, m, delay=4):
    f = C / (label + ".npz")
    if not f.exists():
        z = pack(x, p, torch.float64)
        a = np.stack([rollout(get("frozen", s), z, p, m, delay, True) for s in seeds])
        save(f, lambda w: np.savez_compressed(w, a=a))
    return np.load(f)["a"]


def energy(name, a, y):
    parts = np.zeros(5)
    for v, w in zip(a.reshape(-1, 128), np.broadcast_to(y, a.shape).reshape(-1, 128)):
        i, j = map(np.flatnonzero, (spikes(v), spikes(w)))
        r, c = match(i, j, 2)
        labels = np.full(128, 4)
        for k, times in reversed(
            list(
                enumerate(
                    [
                        np.delete(j, c),
                        np.delete(i, r),
                        np.r_[i[r][i[r] != j[c]], j[c][i[r] != j[c]]],
                        j[c][i[r] == j[c]],
                    ]
                )
            )
        ):
            for t in times:
                labels[max(0, t - 4) : t + 5] = k
        parts += np.bincount(labels, weights=(v - w) ** 2, minlength=5)
    return dict(
        case=name,
        **dict(
            zip(
                ["missed", "extra", "shift", "aligned", "background"],
                parts / parts.sum(),
            )
        ),
    )


def main(task):
    if task == "feedback":
        d = archive("stress-v1", "general16", 24)
        topo = []
        for k in ["low", "base", "high", "short", "long"]:
            m = d[k + "_m"]
            reciprocal = ((m * m.transpose(0, 2, 1)) > 0).sum((1, 2)) // 2
            for gain in [1, 4]:
                a = (
                    load("stress-v1", "general-16-" + k + "-frozen")
                    if gain == 1
                    else predict(
                        "strong" + k,
                        d["x"],
                        d["p"],
                        4 * m,
                        {"short": 2, "long": 8}.get(k, 4),
                    )
                )
                y = (
                    d[k]
                    if gain == 1
                    else np.stack([np.load(C / f"topo{i}.npz")[k] for i in range(24)])
                )
                rows.append(result(f"{k}-{gain}", a, y))
                topo.append(
                    dict(
                        case=f"{k}-{gain}",
                        mean_pairs=reciprocal.mean(),
                        rho=spearmanr(reciprocal, errors(a, y)).statistic,
                    )
                )
        write("loops", topo)
        d = archive("stress-v1", "test16", 64)
        parts = []
        for k in ["1.0", "4.0"]:
            for arm in ["frozen", "mixed", "jitter", "rollout", "forced"]:
                a = load(
                    "stress-v1",
                    f"test-16-{k}-" + ("frozen" if arm == "forced" else arm),
                    "forced" if arm == "forced" else "a",
                )
                rows.append(result(k + arm, a, d[k]))
                if arm in ["frozen", "forced"]:
                    parts.append(energy(k + arm, a, d[k]))
        write("partition", parts)
    elif task == "drift":
        d = archive("check-v1", "duration16", 24)
        for k in ["weak", "strong"]:
            a = load("check-v1", "duration-" + k + "-online")
            reset = np.concatenate(
                [
                    predict(k + str(i), d["x"][..., i : i + 128], d["p"], d[k + "_m"])
                    for i in range(0, 512, 128)
                ],
                -1,
            )
            np.testing.assert_allclose(
                reset[..., :128], a[..., :128], rtol=0, atol=1e-6
            )
            for v, mode in [(a, "continuous"), (reset, "reset")]:
                for width in [32, 128]:
                    for i in range(0, 512, width):
                        z = result(
                            f"{k}-{mode}-{width // 2}ms-{i // 2}",
                            v[..., i : i + width],
                            d[k][..., i : i + width],
                        )
                        rows.append(
                            {
                                q: z[q]
                                for q in [
                                    "case",
                                    "mV",
                                    "relative",
                                    "constant",
                                    "center_mV",
                                    "raw_relative",
                                    "cut",
                                    "n",
                                    "bad",
                                    "caught",
                                    "miss",
                                    "false_alarm",
                                    "all_flag_false",
                                ]
                            }
                        )
    elif task == "range":
        d = archive("check-v1", "shallow16", 24)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
        for mode in ("online", "clip"):
            vals = []
            for k in ["10", "15", "20", "25", "30"]:
                a = (
                    load("check-v1", "shallow-" + k + "-online")
                    if mode == "online"
                    else predict(
                        "clip" + k, d["x"], d[k + "_p"].clip(0.85, 1.15), d[k + "_m"]
                    )
                )
                rows.append(result(mode + k, a, d[k]))
                vals.append(rows[-1])
            for ax, key in zip(axes, ["mV", "relative"]):
                ax.plot([-5, 0, 5, 10, 15], [v[key] for v in vals], "o-", label=mode)
                ax.axvline(0, color="grey", ls="--")
                ax.set(
                    xlabel="Gain radius minus 15% (pp)",
                    ylabel="RMSE (mV)"
                    if key == "mV"
                    else "Mean-removed relative error",
                )
        axes[0].legend()
        fig.savefig(P / "distance.png", dpi=150)
    else:
        raise ValueError(task)
    write(task, rows)


if __name__ == "__main__":
    main(sys.argv[2])
