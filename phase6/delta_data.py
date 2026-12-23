import sim
from base import T, cfg, guard, log, np, path, save, sys
from feedback_data import incoming


def generate(group):
    cells = [sim.Cell(j) for j in range(2)]
    for i in range(cfg["splits"][group]):
        guard()
        f = path(group, i)
        if f.exists():
            continue

        def stim(offset):
            return tuple(
                map(
                    np.stack,
                    zip(
                        *(
                            sim.stimulus(
                                "pair", offset + i + (1000 if group == "test" else 0), j
                            )
                            for j in range(2)
                        )
                    ),
                )
            )[:2]

        x, p = stim(20000)
        donor, t = sim.solve(cells, *stim(30000))
        z = incoming(donor, 4, np.array(cfg["coupling"]))
        late = np.zeros_like(z)
        for j in [0, 1]:
            ix = np.flatnonzero(z[j, 2 - j])
            dst = np.minimum(ix + 1, T - len(ix) + np.arange(len(ix)))
            late[j, 2 - j, dst] = z[j, 2 - j, ix]
        np.testing.assert_array_equal(np.sort(z), np.sort(late))
        q = np.stack([x + z, x + late])
        y, a = sim.solve(cells, q[0], p)
        b, c = sim.solve(cells, q[1], p)
        save(f, lambda w: np.savez_compressed(w, x=q, y=[y, b], p=p, seconds=t + a + c))
    log("prepared", group=group)


if __name__ == "__main__":
    generate(sys.argv[2])
