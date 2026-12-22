"""A matched simulation budget for near-threshold training."""

import sys
from time import perf_counter

from base import T, cfg, guard, log, np, path, save
from sim import Cell, generate, solve


def steps(cells, group, i):
    r = np.random.default_rng([cfg["seed"], 24578, list(cfg["splits"]).index(group), i])
    p = r.uniform(0.85, 1.15, (2, 4))
    x = np.zeros((2, 3, T))

    def step(a):
        x[:, 0, 12:112] = a[:, None]
        return solve(cells, x, p)[0]

    lo = np.zeros(2)
    hi = np.array([1.0, 0.5])
    random = r.uniform(size=(12, 2)) * hi
    amps = []
    traces = []
    if group != "train":
        extremes = np.stack([step(lo), step(hi)]).max(-1)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        y = step(mid)
        amps.append(mid)
        traces.append(y)
        fired = y.max(-1) >= 0
        lo = np.where(fired, lo, mid)
        hi = np.where(fired, mid, hi)
    for a in [0.98 * hi, 1.02 * hi]:
        amps.append(a)
        traces.append(step(a))
    d = dict(p=p, target_amp=amps, target_y=traces, bracket=np.stack([lo, hi]))
    if group == "train":
        d.update(random_amp=random, random_y=np.stack([step(a) for a in random]))
    else:
        d["extremes"] = extremes
    return d


def main():
    group = sys.argv[2]
    cells = [Cell(j) for j in range(4 if group == "four" else 2)]
    for i in range(cfg["splits"][group]):
        guard()
        f = path(group, i)
        if f.exists():
            continue
        start = perf_counter()
        if group in ("pair", "four", "mixed"):
            d = generate("pair" if group == "four" else group, i, cells)
        else:
            d = steps(cells, group, i)
        d["seconds"] = perf_counter() - start
        assert all(np.isfinite(z).all() for z in d.values())
        save(f, lambda w: np.savez_compressed(w, **d))
    log("ready", split=group, n=cfg["splits"][group])
    print("ready", group, flush=True)


if __name__ == "__main__":
    main()
