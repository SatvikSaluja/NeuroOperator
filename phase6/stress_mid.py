"""Exploratory refinement of the transition interval, same test cases."""

from base import T, guard, np, path, save, sys


def run(worker):
    import sim

    cells = [sim.Cell(j) for j in range(16)]
    for i in range(worker, 64, 2):
        guard()
        f = path("mid16", i)
        if f.exists():
            continue
        with np.load(path("test16", i)) as a:
            x, p, m = a["x"], a["p"], a["1.0_m"]
        d = dict(x=x, p=p)
        for k in ["2.5", "3.0", "3.5"]:
            mat = m * float(k)
            y, t = sim.solve(cells, x, p, True, edges=mat)
            z = x.copy()
            for src, dst in zip(*np.nonzero(mat)):
                times = (
                    np.flatnonzero(np.diff(np.r_[False, y[src] >= 0].astype(int)) == 1)
                    + 4
                )
                z[dst, 1 + src % 2, times[times < T]] += mat[src, dst]
            np.testing.assert_array_equal(y, sim.solve(cells, z, p)[0])
            d[k] = y
            d[k + "_m"] = mat
            d[k + "_s"] = t
        save(f, lambda w: np.savez_compressed(w, **d))


if __name__ == "__main__":
    run(int(sys.argv[2]))
