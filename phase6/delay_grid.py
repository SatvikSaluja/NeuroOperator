"""Hold donor events and 0.5 ms recording bins fixed, refine only the target solve."""

import csv

import sim
from base import guard, np, path, run, save

cells = [sim.Cell(j) for j in range(2)]
effects = []
for i in range(64):
    guard()
    f = path("refinement", i)
    with np.load(path("timing", i)) as a, np.load(path("delay", i)) as b:
        if not f.exists():
            vals = []
            for n in (40, 80, 160):
                sim.h.dt = 1 / n
                sim.steps = n // 2
                y = sim.solve(cells, a["x"] + a["z"], a["p"])[0]
                yp = sim.solve(cells, a["x"] + b["new"][0], a["p"])[0]
                if n == 40:
                    np.testing.assert_array_equal(y, a["y"])
                    np.testing.assert_array_equal(yp, b["y"][0])
                vals.append([y, yp])
            save(f, lambda w: np.savez_compressed(w, v=vals))
    with np.load(f) as z:
        effects.append(z["v"][:, 1] - z["v"][:, 0])
d = np.stack(effects)
boot = np.random.default_rng(603).integers(64, size=(10000, 64))
with (run / "refinement.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["steps_ms", "effect_rms", "low", "high", "relative_to_160"])
    for k, n in enumerate((40, 80, 160)):
        sq = (d[:, k] ** 2).mean((1, 2))
        w.writerow(
            [
                n,
                np.sqrt(sq.mean()),
                *np.quantile(np.sqrt(sq[boot].mean(1)), [0.025, 0.975]),
                np.linalg.norm(d[:, k] - d[:, 2]) / np.linalg.norm(d[:, 2]),
            ]
        )
