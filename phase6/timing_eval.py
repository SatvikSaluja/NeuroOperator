from base import cfg, load, np, root, run
from train2 import model, torch

from evaluate import forecast, row, write


@torch.no_grad()
def main():
    n = 512
    cfg["splits"]["timing"] = n
    d = load("timing")
    train = load("count")
    assert not set(map(tuple, d["p"].reshape(-1, 4))) & set(
        map(tuple, train["p"].reshape(-1, 4))
    )
    boot = np.random.default_rng(7721).integers(n, size=(10000, n))
    effect = d["b"] - d["y"]
    norm = lambda x: np.mean(x * x, axis=(1, 2))
    a = norm(effect)
    b = norm(d["y"] - d["y"].mean(-1, keepdims=True))
    ratio = np.sqrt(a[boot].mean(1) / b[boot].mean(1))
    row(
        "intervention",
        n=n,
        unchanged=int((a == 0).sum()),
        rms_mV=np.sqrt(a.mean()),
        ratio=np.sqrt(a.mean() / b.mean()),
        low=np.quantile(ratio, 0.025),
        high=np.quantile(ratio, 0.975),
        donor_s=d["cost"][:, 0].mean(),
    )
    for arm in ["solo", "donor", "shuffled", "matched", "count", "uniform"]:
        folder = run if arm in ("count", "uniform") else root / "feedback-v3"
        vals = []
        ratios = []
        for seed in cfg["seeds"]:
            out = []
            for j in range(2):
                m = model(j, "original", seed).double()
                m.load_state_dict(
                    torch.load(
                        folder / f"models/{arm}-{j}-{seed}.pt", weights_only=True
                    )["weights"]
                )

                def pred(k):
                    return forecast(m, d["x"][:, j] + d[k][:, j], d["p"][:, j])

                out.append(pred("altered") - pred("z"))
            z = np.stack(out, 1)
            vals.append(norm(z - effect))
            ratios.append(norm(z))
            row(
                "effect_seed",
                arm=arm,
                seed=seed,
                relative=float(np.linalg.norm(z - effect) / np.linalg.norm(effect)),
                rms_ratio=float(np.linalg.norm(z) / np.linalg.norm(effect)),
            )
        err = np.array(vals)
        w = np.bincount(
            boot.ravel() + n * np.repeat(np.arange(len(boot)), n),
            minlength=n * len(boot),
        ).reshape(-1, n)
        stat = np.sqrt((w @ err.T) / (w @ a)[:, None]).mean(1)
        row(
            "effect",
            arm=arm,
            relative=np.sqrt(err.mean(1) / a.mean()).mean(),
            low=np.quantile(stat, 0.025),
            high=np.quantile(stat, 0.975),
            rms_ratio=np.sqrt(np.mean(ratios, 1) / a.mean()).mean(),
        )
    write()


if __name__ == "__main__":
    main()
