"""Fourth grid for the 64-case delay audit, preserving earlier cached trajectories."""

import csv

import sim
from base import guard, np, path, run, save

cells = [sim.Cell(i) for i in range(2)]
sim.h.dt = 1 / 320
sim.steps = 160
all_cases = []
for i in range(64):
    guard()
    f = path("fine320", i)
    if not f.exists():
        with np.load(path("timing", i)) as a, np.load(path("delay", i)) as b:
            y = sim.solve(cells, a["x"] + a["z"], a["p"])[0]
            yp = sim.solve(cells, a["x"] + b["new"][0], a["p"])[0]
        save(f, lambda w: np.savez_compressed(w, v=[y, yp]))
    with np.load(path("refinement", i)) as a, np.load(f) as b:
        all_cases.append(np.concatenate([a["v"], b["v"][None]]))
v = np.stack(all_cases)
diff = v[:, :, 1] - v[:, :, 0]
with (run / "refinement320.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["steps_ms", "effect_rms", "relative_to_320", "relative_to_next"])
    for j, n in enumerate([40, 80, 160, 320]):

        def err(k):
            return np.linalg.norm(diff[:, j] - diff[:, k]) / np.linalg.norm(diff[:, k])

        w.writerow(
            [n, np.sqrt(np.mean(diff[:, j] ** 2)), err(3), err(j + 1) if j < 3 else ""]
        )
