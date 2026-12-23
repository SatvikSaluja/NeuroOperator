"""No training-pair observations. Recompute donor cells independently."""

import sim
from base import cfg, guard, log, np, path, save, sys
from feedback_data import incoming, schedule


def run():
    cells = [sim.Cell(j) for j in range(2)]
    n = cfg["splits"]["pair"]
    for i in range(n):
        guard()
        f = path("donor", i)
        if f.exists():
            continue
        x, p = schedule("pair", i, 2)
        src, theta = schedule("pair", (i + 1) % n, 2)
        solo, t = sim.solve(cells, src, theta)
        z = x + incoming(solo, 4, np.array(cfg["coupling"]))
        y, u = sim.solve(cells, z, p)
        save(f, lambda w: np.savez_compressed(w, x=z, p=p, y=y, seconds=t + u))
    log("donor", count=n)


def test():
    cells = [sim.Cell(j) for j in range(8)]
    g = np.array(cfg["coupling"])
    for i in range(cfg["splits"].get("ring", cfg["splits"]["test"])):
        guard()
        f = path("mixedring", i)
        if f.exists():
            continue
        # Distinct schedule for each cell and no overlap with previous cases.
        x, p, _ = map(
            np.stack,
            zip(
                *(
                    sim.stimulus("pair", 1024 + 12 * i + (i + j) % 4 + 4 * (j // 4), j)
                    for j in range(8)
                )
            ),
        )
        d = dict(x=x, p=p, solo=sim.solve(cells, x, p)[0])
        for k, delay, scale in [("standard", 4, 1), ("stress", 8, 1.5)]:
            sim.D = delay
            cfg["coupling"] = (g * scale).tolist()
            y = sim.solve(cells, x, p, True)[0]
            z = incoming(y, delay, g * scale)
            np.testing.assert_array_equal(y, sim.solve(cells, x + z, p)[0])
            d[k] = y
            d[k + "_in"] = z
        save(f, lambda w: np.savez_compressed(w, **d))
    log("mixedring", count=cfg["splits"].get("ring", cfg["splits"]["test"]))


if __name__ == "__main__":
    if sys.argv[2] == "train":
        run()
    else:
        test()
