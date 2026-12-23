from base import cfg, guard, load, np, save
from feedback2 import integrate
from long_fit import START, key, model, models, torch

from evaluate import rmse, row, scores, write


@torch.no_grad()
def main():
    d = load("ring")
    n = len(d["x"])
    values = {}
    for k in [START, 2 * START, 4 * START]:
        v = []
        for s in cfg["seeds"]:
            guard()
            ms = [model(c, "original", s).double() for c in range(2)]
            for c, m in enumerate(ms):
                m.load_state_dict(
                    torch.load(key(c, s, k), weights_only=True)["weights"]
                )
            f = models / f"forecast-{k}-{s}.npz"
            if not f.exists():
                checks = []
                pred = np.concatenate(
                    [
                        integrate(
                            ms, d["x"][i : i + 32], d["p"][i : i + 32], True, checks
                        )
                        for i in range(0, n, 32)
                    ]
                )
                save(f, lambda w: np.savez_compressed(w, pred=pred, audit=max(checks)))
            with np.load(f) as z:
                pred = z["pred"]
                v.append(rmse(pred, d["y"]).mean(1))
                row(
                    "seed",
                    updates=k,
                    seed=s,
                    audit=float(z["audit"]),
                    **scores(pred.reshape(-1, 128), d["y"].reshape(-1, 128)),
                )
            print(k, s, flush=True)
        values[k] = np.mean(v, 0)
    boot = np.random.default_rng(7429).integers(n, size=(10000, n))
    for k, b in [(4 * START, START), (2 * START, START), (4 * START, 2 * START)]:
        gap = values[k] - values[b]
        lo, hi = np.quantile(gap[boot].mean(1), [0.025, 0.975])
        row(
            "paired",
            arm=k,
            control=b,
            mean=values[k].mean(),
            baseline=values[b].mean(),
            delta=gap.mean(),
            low=lo,
            high=hi,
            wins=int((gap < 0).sum()),
            primary=int((k, b) == (4 * START, START)),
        )
    for i in range(n):
        row("cases", schedule=i, **{str(k): v[i] for k, v in values.items()})
    write()


if __name__ == "__main__":
    main()
