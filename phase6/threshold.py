"""A held-out current sweep bracketing first sampled spikes in each cell."""

from base import T, cfg, guard, np, path, save, sys


def generate():
    from sim import Cell, solve

    cells = [Cell(0), Cell(1)]
    for i in range(16):
        guard()
        f = path("threshold", i)
        if f.exists():
            continue
        p = np.random.default_rng([cfg["seed"], 18644, i]).uniform(0.85, 1.15, (2, 4))
        x = np.zeros((2, 3, T))

        def step(a):
            x[:, 0, 12:112] = a[:, None]
            return solve(cells, x, p)[0]

        lo = np.zeros(2)
        hi = np.array([1.0, 0.5])
        assert np.all(step(lo).max(1) < 0) and np.all(step(hi).max(1) > 0)
        for _ in range(10):
            mid = (lo + hi) / 2
            spikes = step(mid).max(1) >= 0
            lo = np.where(spikes, lo, mid)
            hi = np.where(spikes, mid, hi)
        levels = np.array([0.65 * hi, 0.98 * hi, 1.02 * hi, 1.5 * hi, [1.55, 0.70]])
        y = np.array([step(a) for a in levels])
        save(f, lambda w: np.savez_compressed(w, p=p, levels=levels, y=y))


def report():
    from evaluate import extra, forecast, plan, restore, row, scores, torch, write

    d = extra("threshold", 16)
    with torch.no_grad():
        for q in plan():
            if q[3:] != (cfg["width"], cfg["splits"]["train"], "all"):
                continue
            c = q[0]
            m = restore(q)
            for j, label in enumerate(
                ["below", "near_below", "near_above", "low", "high"]
            ):
                x = np.zeros((16, 3, T))
                x[:, 0, 12:112] = d["levels"][:, j, c, None]
                pred = forecast(m, x, d["p"][:, c])
                y = d["y"][:, j, c]
                row(
                    "threshold",
                    cell=c,
                    model=q[1],
                    seed=q[2],
                    level=label,
                    spiking=int((y.max(1) >= 0).sum()),
                    predicted_spiking=int((pred.max(1) >= 0).sum()),
                    **scores(pred, y),
                )
    write()


if __name__ == "__main__":
    generate() if sys.argv[2] == "generate" else report()
