"""Reconstruct every coupled simulation using explicit event lists."""

from base import D, T, cfg, guard, log, np, path, sys
from sim import Cell, solve


def check(n):
    cells = [Cell(i) for i in range(n)]
    err = []
    for i in range(cfg["splits"]["pair"]):
        guard()
        with np.load(path("pair" if n == 2 else "four", i)) as z:
            x, p, y = z["x"], z["p"], z["linked"]
        # NEURON independent external events, no online network code.
        for j in range(n):
            channel = 1 if j % 2 == 0 else 2
            for t in np.flatnonzero(np.diff(np.r_[False, y[j] >= 0].astype(int)) == 1):
                if t + D < T:
                    x[(j + 1) % n, channel, t + D] += cfg["coupling"][channel - 1]
        fresh, _ = solve(cells, x, p)
        np.testing.assert_array_equal(y, fresh)
        err.append(float(np.max(np.abs(y - fresh))))
    print(n, len(err), max(err))
    log("independent_event_replay", cells=n, count=len(err), maximum=max(err))


if __name__ == "__main__":
    check(int(sys.argv[2]))
