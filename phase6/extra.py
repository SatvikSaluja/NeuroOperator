import sim
from base import cfg, dt, guard, log, np, path, save, stimulus, sys
from sim import Cell, generate, h, solve


def extra(mode):
    if mode.startswith("clock"):
        h.dt = 1 / int(mode[5:])
        sim.steps = round(dt / h.dt)
    if mode in ["E", "I"]:
        j = int(mode == "I")
        cells = [Cell(j)]
        for i in range(25):
            guard()
            f = path("time" + mode, i)
            if f.exists():
                continue
            x, p, k = stimulus("train", i, j)
            y, cost = solve(cells, x[None], p[None])
            with np.load(path("train", i)) as z:
                np.testing.assert_allclose(y[0], z["y"][j], atol=1e-8, rtol=0)
            save(f, lambda w: np.savez(w, cost=cost))
        return
    cells = [
        Cell(j, "L5" if mode == "layer5" else "L2")
        for j in range(4 if mode == "four" else 2)
    ]
    n = cfg["splits"]["train"] if mode == "deriv" else cfg["splits"]["pair"]
    for i in range(n):
        guard()
        f = path(mode, i)
        if f.exists():
            continue
        if mode == "deriv":
            with np.load(path("train", i)) as z:
                x, p = z["x"], z["p"]
            r = np.random.default_rng([cfg["seed"], i, 820])
            delta = np.eye(4)[r.integers(4, size=2)] * cfg["h"]
            d = dict(
                delta=delta,
                plus=solve(cells, x, p + delta)[0],
                minus=solve(cells, x, p - delta)[0],
            )
        elif mode == "four":
            d = generate("pair", i, cells)
            with np.load(path("pair", i)) as z:
                np.testing.assert_allclose(z["y"], d["y"][:2], atol=1e-8, rtol=0)
        else:
            d = generate("test", i, cells)
        save(f, lambda w: np.savez_compressed(w, **d))
    log("extra", mode=mode, n=n)


if __name__ == "__main__":
    extra(sys.argv[2])
