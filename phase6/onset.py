"""Fixed-pulse control. Independent draws without centering on case-specific thresholds."""

from base import T, cfg, guard, load, np, root, save, sys

d = root / "onset-v1"


def generate():
    from sim import Cell, solve

    cells = [Cell(0), Cell(1)]
    for i in range(256):
        guard()
        f = d / "data" / f"{i}.npz"
        if f.exists():
            continue
        r = np.random.default_rng([83077, i])
        p = r.uniform(0.85, 1.15, (2, 4))
        x = np.zeros((2, 3, T))
        x[:, 0, 12:112] = r.uniform([0.14, 0.03], [0.165, 0.075])[:, None]
        y, cost = solve(cells, x, p)
        save(f, lambda w: np.savez_compressed(w, x=x, p=p, y=y, cost=cost))


if __name__ == "__main__" and sys.argv[2] == "generate":
    (d / "data").mkdir(exist_ok=True)
    generate()


def evaluate():
    import csv

    import torch
    from train2 import model

    from evaluate import forecast

    torch.set_grad_enabled(False)
    tr = load("train")
    cases = []
    for i in range(256):
        with np.load(d / "data" / f"{i}.npz") as z:
            cases.append(dict(z))
    x, p, y = [np.stack([r[k] for r in cases]) for k in ("x", "p", "y")]
    fired = y.max(-1) >= 0

    def basis(z, n):
        a, b = (z[:, 2:] - 1).T
        return np.column_stack([np.ones(len(z)), a, b, a * a, a * b, b * b][:n])

    errors = {}
    rows = []
    for c in range(2):
        truth = fired[:, c]
        forecasts = {}
        for name, n in [("constant", 1), ("linear", 3), ("quadratic", 6)]:
            co = np.linalg.lstsq(
                basis(tr["p"][:, c], n), tr["bracket"][:, :, c].mean(1), rcond=None
            )[0]
            forecasts[name] = (x[:, c, 0, 12] >= basis(p[:, c], n) @ co)[None]
        for arm in ["original", "random", "target", "random_spike", "target_spike"]:
            forecasts[arm] = np.array(
                [
                    forecast(model(c, arm, s), x[:, c], p[:, c]).max(-1) >= 0
                    for s in cfg["seeds"]
                ]
            )
        for k, a in forecasts.items():
            err = (a != truth).mean(0)
            errors.setdefault(k, []).append(err)
            rows.append(
                [
                    c,
                    k,
                    int(truth.sum()),
                    err.mean(),
                    a[:, ~truth].mean(),
                    1 - a[:, truth].mean(),
                ]
            )
    with (d / "firing.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "cell",
                "model",
                "count_firing",
                "error",
                "false_positive_rate",
                "miss_rate",
            ]
        )
        w.writerows(rows)
    sample = np.random.default_rng(3201).integers(256, size=(10000, 256))
    with (d / "paired.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "error", "delta_vs_target_spike", "low", "high"])
        for k, vals in errors.items():
            delta = np.mean(vals, 0) - np.mean(errors["target_spike"], 0)
            w.writerow(
                [
                    k,
                    np.mean(vals),
                    delta.mean(),
                    *np.quantile(delta[sample].mean(1), [0.025, 0.975]),
                ]
            )


if __name__ == "__main__" and sys.argv[2] == "eval":
    evaluate()
