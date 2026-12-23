import feedback2 as fb
from base import cfg, guard, load, np, run
from feedback_train import checkpoint, model, optimize, torch

from evaluate import rmse, row, scores, write


def fit():
    cfg["splits"]["pair"] = 384
    d = load("pair")
    for seed in cfg["seeds"]:
        optimize(
            seed,
            d,
            [
                ("shortMatched", d["x"] + d["standard_in"], d["standard"]),
                ("shortSolo", d["x"], d["solo"]),
            ],
        )


@torch.no_grad()
def test():
    d = load("ring")
    n = len(d["x"])
    boot = np.random.default_rng(4457).integers(n, size=(10000, n))
    for method in ["matched", "solo"]:
        short = []
        long = []
        f1 = []
        for seed in cfg["seeds"]:
            guard()
            ms = [model(c, "original", seed).double() for c in range(2)]
            for c, m in enumerate(ms):
                m.load_state_dict(
                    torch.load(
                        checkpoint(c, "short" + method.title(), seed), weights_only=True
                    )["weights"]
                )
            audit = []
            pred = np.concatenate(
                [
                    fb.integrate(
                        ms, d["x"][i : i + 32], d["p"][i : i + 32], True, audit
                    )
                    for i in range(0, n, 32)
                ]
            )
            with np.load(run / f"models/out-{method}384-{seed}.npz") as z:
                other = z["online"]
            short.append(rmse(pred, d["y"]).mean(1))
            long.append(rmse(other, d["y"]).mean(1))
            f1.append(scores(pred.reshape(-1, 128), d["y"].reshape(-1, 128))["f1"])
        gap = (np.array(long) - np.array(short)).mean(0)
        lo, hi = np.quantile(gap[boot].mean(1), [0.025, 0.975])
        row(
            "duration",
            arm=method,
            short=np.mean(short),
            short_f1=np.mean(f1),
            long=np.mean(long),
            long_minus_short=gap.mean(),
            low=lo,
            high=hi,
        )
    write()


if __name__ == "__main__":
    fit()
    test()
