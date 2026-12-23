"""Split between open-loop response error and closed-loop prediction."""

import feedback2 as fb
import matplotlib.pyplot as plt
from base import cfg, guard, load, np, run
from feedback_train import arms, checkpoint, model, torch

from evaluate import forecast, rmse, row, scores, write


@torch.no_grad()
def evaluate():
    d = load("test")
    x, p = d["x"], d["p"]
    train = load("pair")
    assert not set(map(tuple, p.reshape(-1, 4))) & set(
        map(tuple, train["p"].reshape(-1, 4))
    )
    g = np.array(cfg["coupling"])
    n = len(x)
    boot = np.random.default_rng(21735).integers(n, size=(10000, n))
    names = ["original", *arms]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, (protocol, delay, scale) in zip(
        axes, [("standard", 4, 1), ("stress", 8, 1.5)]
    ):
        fb.D = delay
        cfg["coupling"] = (scale * g).tolist()
        errors = {}
        f1 = {}
        for a in names:
            for seed in cfg["seeds"]:
                guard()
                ms = [model(c, "original", seed) for c in range(2)]
                if a != "original":
                    for c, m in enumerate(ms):
                        m.load_state_dict(
                            torch.load(checkpoint(c, a, seed), weights_only=True)[
                                "weights"
                            ]
                        )

                def predict(raw):
                    return np.stack(
                        [forecast(ms[j % 2], raw[:, j], p[:, j]) for j in range(8)], 1
                    )

                online = fb.integrate(ms, x, p, True)
                y = d[protocol]
                oracle = predict(x + d[protocol + "_in"])
                off = predict(x)
                for mode, r, t in [
                    ("online", online, y),
                    ("oracle", oracle, y),
                    ("ignore", off, y),
                    ("isolated", off, d["solo"]),
                ]:
                    vals = rmse(r, t)
                    met = scores(r.reshape(-1, 128), t.reshape(-1, 128))
                    row(
                        "seed",
                        protocol=protocol,
                        arm=a,
                        mode=mode,
                        seed=seed,
                        E=vals[:, ::2].mean(),
                        I=vals[:, 1::2].mean(),
                        **met,
                    )
                    errors.setdefault((a, mode), []).append(vals.mean(1))
                    f1.setdefault((a, mode), []).append(met["f1"])
        avg = {k: np.mean(v, 0) for k, v in errors.items()}
        for (a, mode), value in avg.items():
            row(
                "summary",
                protocol=protocol,
                arm=a,
                mode=mode,
                rmse=value.mean(),
                f1=np.mean(f1[a, mode]),
            )
            for i, r in enumerate(value):
                row(
                    "cases",
                    protocol=protocol,
                    arm=a,
                    mode=mode,
                    case=i,
                    family=cfg["stimuli"][i % 4],
                    rmse=r,
                )
            for control in ["solo", "original", "shuffled"]:
                if control == a:
                    continue
                diff = value - avg[control, mode]
                lo, hi = np.quantile(diff[boot].mean(1), [0.025, 0.975])
                row(
                    "paired",
                    protocol=protocol,
                    arm=a,
                    mode=mode,
                    control=control,
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    wins=int((diff < 0).sum()),
                    primary=int(
                        (protocol, a, mode, control)
                        == ("standard", "matched", "online", "solo")
                    ),
                )
        for j, mode in enumerate(["online", "oracle", "isolated"]):
            v = np.stack([avg[a, mode] for a in names])
            m = v.mean(1)
            lo, hi = np.quantile(v[:, boot].mean(-1), [0.025, 0.975], axis=1)
            ax.errorbar(
                np.arange(4) + (j - 1) * 0.16,
                m,
                yerr=[m - lo, hi - m],
                fmt="o",
                capsize=3,
                label=["Online", "Reference events", "Isolated"][j],
                color=["#a34525", "#247974", "#3d527d"][j],
            )
        ax.set_xticks(range(4), ["Original", "Solo", "Matched", "Shuffled"])
        ax.set_title(
            "Standard coupling" if delay == 4 else "Stronger, delayed coupling"
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean voltage RMSE (mV)")
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(run / "effects.png", dpi=170)
    write()


if __name__ == "__main__":
    evaluate()
