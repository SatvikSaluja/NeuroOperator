"""Reintegrate training stimuli after replacing recurrent event times."""

from base import T, cfg, guard, log, np, path, root, save
from sim import Cell, solve


def generate():
    cells = [Cell(0), Cell(1)]
    n = cfg["splits"]["pair"]
    rows = []
    for i in range(n):
        with np.load(root / f"feedback-v3/data/pair-{i:04}.npz") as z:
            rows.append({k: z[k] for k in ("x", "p", "solo", "standard_in")})
    solo = np.stack([r["solo"] for r in rows])
    times = np.diff((solo >= 0).astype(int), axis=-1, prepend=0)[:, :, : T - 4] > 0
    counts = times.sum(-1)
    fallback = 0
    for i, r in enumerate(rows):
        guard()
        want = rows[(i + 1) % n]["standard_in"]
        for arm in ("count", "uniform"):
            f = path(arm, i)
            added = np.zeros_like(want)
            source = []
            for j, g in enumerate(cfg["coupling"]):
                rng = np.random.default_rng([cfg["seed"], i, j])
                k = np.count_nonzero(want[1 - j, 1 + j])
                pool = np.flatnonzero((counts[:, j] == k) & (np.arange(n) != i))
                if arm == "count" and len(pool):
                    idx = int(rng.choice(pool))
                    bins = 4 + np.flatnonzero(times[idx, j])
                else:
                    fallback += int(arm == "count")
                    idx = -1
                    bins = rng.choice(np.arange(4, T), k, replace=False)
                source.append(idx)
                added[1 - j, j + 1, bins] = g
            np.testing.assert_array_equal((added > 0).sum(-1), (want > 0).sum(-1))
            x = r["x"] + added
            if f.exists():
                with np.load(f) as old:
                    np.testing.assert_array_equal(old["x"], x)
                continue
            y, t = solve(cells, x, r["p"])
            save(
                f,
                lambda w: np.savez_compressed(
                    w, x=x, p=r["p"], y=y, source=source, seconds=t
                ),
            )
    log("matched_counts", fallback=fallback, channels=2 * n)


if __name__ == "__main__":
    generate()
