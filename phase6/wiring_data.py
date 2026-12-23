"""Rows send, columns receive. Conductances are prior to receptor gains."""

from base import D, T, cfg, guard, log, np, path, save, sys
from sim import Cell, solve, stimulus


def graph(i):
    rng = np.random.default_rng([cfg["seed"], 7743, i])
    ids = np.arange(16)
    w = np.array(cfg["coupling"])[ids % 2, None]
    ring = np.roll(np.eye(16), 1, axis=1) * w
    single = np.zeros_like(ring)
    for j in ids:
        single[rng.choice(ids[ids % 2 != j % 2]), j] = 1

    def draw():
        m = np.zeros_like(ring)
        for j in ids:
            for k in (0, 1):
                m[rng.choice(ids[(ids != j) & (ids % 2 == k)], 2, replace=False), j] = 1
        assert not m.trace() and np.all(m.sum(0) == 4)
        return m * w

    full = draw()
    return dict(
        ring=ring, rewired=single * w, sparse=full / 4, full=full, wrong=draw() / 4
    )


def main():
    cells = [Cell(i) for i in range(16)]
    for i in range(int(sys.argv[2]), cfg["splits"]["pair"], 2):
        guard()
        f = path("pair", i)
        if f.exists():
            continue
        x, p, _ = map(
            np.stack,
            zip(
                *(
                    stimulus("pair", 4096 + 16 * i + (i + j) % 4 + 4 * (j // 4), j)
                    for j in range(16)
                )
            ),
        )
        d = dict(x=x, p=p)
        for name, m in graph(i).items():
            d[name + "_edges"] = m
            if name == "wrong":
                continue
            y, t = solve(cells, x, p, True, edges=m)
            if name == "ring" and i < 2:
                np.testing.assert_array_equal(y, solve(cells, x, p, True)[0])
            # Independently supply all presynaptic events to isolated cells.
            z = x.copy()
            for src, dst in zip(*np.nonzero(m)):
                times = (
                    np.flatnonzero(np.diff(np.r_[False, y[src] >= 0].astype(int)) == 1)
                    + D
                )
                z[dst, 1 + src % 2, times[times < T]] += m[src, dst]
            np.testing.assert_array_equal(y, solve(cells, z, p)[0])
            d[name] = y
            d[name + "_s"] = t
        save(f, lambda out: np.savez_compressed(out, **d))
        if i % 32 < 2:
            print(i, flush=True)
    log("replay_complete", worker=sys.argv[2])


if __name__ == "__main__":
    main()
