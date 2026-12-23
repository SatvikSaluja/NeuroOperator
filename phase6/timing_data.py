import sim
from base import T, cfg, guard, log, np, path, save
from feedback_data import incoming


def make():
    cells = [sim.Cell(j) for j in range(2)]
    for i in range(512):
        guard()
        f = path("timing", i)
        if f.exists():
            continue

        def draw(offset):
            return tuple(
                map(
                    np.stack,
                    zip(*(sim.stimulus("pair", offset + i, j) for j in range(2))),
                )
            )[:2]

        x, p = draw(22000)
        donor, t = sim.solve(cells, *draw(24000))
        z = incoming(donor, 4, np.array(cfg["coupling"]))
        altered = np.zeros_like(z)
        for j, g in enumerate(cfg["coupling"]):
            rng = np.random.default_rng([488223, i, j])
            bins = rng.choice(
                np.arange(4, T), np.count_nonzero(z[1 - j, j + 1]), replace=False
            )
            altered[1 - j, j + 1, bins] = g
        np.testing.assert_array_equal(np.sort(z), np.sort(altered))
        y, t0 = sim.solve(cells, x + z, p)
        b, t1 = sim.solve(cells, x + altered, p)
        save(
            f,
            lambda w: np.savez_compressed(
                w, x=x, p=p, z=z, altered=altered, y=y, b=b, cost=[t, t0, t1]
            ),
        )
    log("timing", count=512)


if __name__ == "__main__":
    make()
