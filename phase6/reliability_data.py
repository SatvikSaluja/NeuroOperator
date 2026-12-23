"""New calibration events and paired coupling shift on the scale test schedules."""

import sim
from base import cfg, guard, log, np, path, save, sys
from feedback_data import incoming


def run(group):
    assert group in ("cal", "shift")
    cells = [sim.Cell(j) for j in range(16)]
    if group == "shift":
        sim.D = 8
        cfg["coupling"] = (1.5 * np.array(cfg["coupling"])).tolist()
    for i in range(cfg["splits"]["ring"]):
        guard()
        f = path(group, i)
        if f.exists():
            continue
        if group == "cal":
            x, p, _ = map(
                np.stack,
                zip(
                    *(
                        sim.stimulus(
                            "pair", 8192 + i * 16 + (i + j) % 4 + 4 * (j // 4), j
                        )
                        for j in range(16)
                    )
                ),
            )
        else:
            with np.load(path("ring", i)) as z:
                x, p = z["x"], z["p"]
        y, t = sim.solve(cells, x, p, True)
        z = incoming(y, sim.D, np.array(cfg["coupling"]))
        np.testing.assert_array_equal(y, sim.solve(cells, x + z, p)[0])
        save(f, lambda w: np.savez_compressed(w, x=x, p=p, y=y, elapsed=t))
    log("replayed", group=group, n=cfg["splits"]["ring"])


if __name__ == "__main__":
    run(sys.argv[2])
