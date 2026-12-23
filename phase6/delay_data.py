from base import T, guard, log, np, path, save
from sim import Cell, solve


def generate():
    cells = [Cell(0), Cell(1)]
    for i in range(256):
        guard()
        f = path("delay", i)
        if f.exists():
            continue
        with np.load(path("timing", i)) as d:
            x, p, z = d["x"], d["p"], d["z"]
            np.testing.assert_array_equal(solve(cells, x + z, p)[0], d["y"])
        records = []
        for delta in [1, 2, 4, 8]:
            new = np.zeros_like(z)
            shifts = []
            for j in range(2):
                channel = 2 - j
                t = np.flatnonzero(z[j, channel])
                u = np.minimum(t + delta, T - len(t) + np.arange(len(t)))
                new[j, channel, u] = z[j, channel, t]
                shifts.extend(u - t)
            np.testing.assert_array_equal(np.sort(new), np.sort(z))
            y, c = solve(cells, x + new, p)
            records.append((new, y, sum(shifts), len(shifts), c))
        q, y, s, n, c = map(np.stack, zip(*records))
        save(f, lambda w: np.savez_compressed(w, new=q, y=y, shifts=s, n=n, seconds=c))
    log("delay", count=256)


if __name__ == "__main__":
    generate()
