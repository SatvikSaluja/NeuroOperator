import sim
from base import T, cfg, guard, log, np, path, save, sys


def graph(i, group, n, degree=4):
    ids = np.arange(n)
    m = np.zeros((n, n))
    rng = np.random.default_rng(
        [cfg["seed"], i, list(cfg["splits"]).index(group), n, degree]
    )
    for j in ids:
        for k in [0, 1]:
            src = rng.choice(
                ids[(ids != j) & (ids % 2 == k)], degree // 2, replace=False
            )
            m[src, j] = cfg["coupling"][k] / degree
    return m


def run(group, n, worker, workers):
    layer = group == "l5"
    split = "general" if layer else group
    cells = [sim.Cell(j, "L5" if layer and j % 2 == 0 else "L2") for j in range(n)]
    for i in range(worker, cfg["splits"][split], workers):
        guard()
        f = path(group + str(n), i)
        if f.exists():
            continue
        off = 100000 * list(cfg["splits"]).index(split)
        x, p, _ = map(
            np.stack,
            zip(
                *(
                    sim.stimulus("pair", off + 128 * i + 4 * (j // 4) + (i + j) % 4, j)
                    for j in range(n)
                )
            ),
        )
        m = graph(i, split, n)
        opts = {"base": (m, 4)}
        if group in ("train", "test", "cal"):
            opts = {
                str(float(k)): (m * k, 4)
                for k in ([1, 4] if group == "train" else cfg["gain"])
            }
        if group == "general":
            rng = np.random.default_rng([cfg["seed"], 9, i])
            z = m * rng.uniform(0.25, 1.75, m.shape)
            z *= m.sum(0) / z.sum(0)
            opts.update(
                low=(graph(i, split, n, 2), 4),
                high=(graph(i, split, n, 8), 4),
                short=(m, 2),
                long=(m, 8),
                hetero=(z, 4),
            )
        d = dict(x=x, p=p)
        for k, (mat, delay) in opts.items():
            sim.D = delay
            y, t = sim.solve(cells, x, p, True, edges=mat)
            z = x.copy()
            for src, dst in zip(*np.nonzero(mat)):
                times = (
                    np.flatnonzero(np.diff(np.r_[False, y[src] >= 0].astype(int)) == 1)
                    + delay
                )
                z[dst, 1 + src % 2, times[times < T]] += mat[src, dst]
            np.testing.assert_array_equal(y, sim.solve(cells, z, p)[0])
            d[k] = y
            d[k + "_m"] = mat
            d[k + "_s"] = t
        save(f, lambda w: np.savez_compressed(w, **d))
        if i < workers:
            print(group, n, i, t, flush=True)
    log("replayed", group=group, size=n, worker=worker)


if __name__ == "__main__":
    run(sys.argv[2], *map(int, sys.argv[3:]))
