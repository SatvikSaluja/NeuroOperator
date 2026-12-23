from time import perf_counter

import sim
from base import T, cfg, guard, log, np, path, save, sys


def schedule(group, i, n):
    # Same stimulus law across cohorts, disjoint index ranges.
    offset = 0 if group == "pair" else cfg["splits"]["pair"]
    return tuple(
        map(np.stack, zip(*(sim.stimulus("pair", offset + i, j) for j in range(n))))
    )[:2]


def incoming(y, delay, g):
    z = np.zeros((len(y), 3, T))
    for j, v in enumerate(y):
        t = np.flatnonzero((v >= 0) & (np.r_[-65, v[:-1]] < 0)) + delay
        z[(j + 1) % len(y), 1 + j % 2, t[t < T]] = g[j % 2]
    return z


def generate(group):
    n = 2 if group == "pair" else 8
    cells = [sim.Cell(i) for i in range(n)]
    g = np.array(cfg["coupling"])
    for i in range(cfg["splits"][group]):
        guard()
        f = path(group, i)
        if f.exists():
            continue
        start = perf_counter()
        x, p = schedule(group, i, n)
        d = dict(x=x, p=p, solo=sim.solve(cells, x, p)[0])
        for k, delay, scale in [("standard", 4, 1), ("stress", 8, 1.5)][
            : 1 if n == 2 else 2
        ]:
            sim.D = delay
            cfg["coupling"] = (g * scale).tolist()
            y = sim.solve(cells, x, p, True)[0]
            z = incoming(y, delay, g * scale)
            np.testing.assert_array_equal(y, sim.solve(cells, x + z, p)[0])
            d[k] = y
            d[k + "_in"] = z
        d["seconds"] = perf_counter() - start
        save(f, lambda w: np.savez_compressed(w, **d))
    log("replayed", group=group, count=cfg["splits"][group])


def shuffle():
    cells = [sim.Cell(i) for i in range(2)]
    n = cfg["splits"]["pair"]
    for i in range(n):
        guard()
        f = path("shuffled", i)
        if f.exists():
            continue
        with np.load(path("pair", i)) as d, np.load(path("pair", (i + 1) % n)) as other:
            x = d["x"] + other["standard_in"]
            y, t = sim.solve(cells, x, d["p"])
            save(f, lambda w: np.savez_compressed(w, x=x, y=y, seconds=t))
    log("shuffled", count=n)


if __name__ == "__main__":
    if sys.argv[2] == "shuffle":
        shuffle()
    else:
        generate(sys.argv[2])
