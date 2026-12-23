"""Secondary grid sensitivity check, same exogenous events and parameters."""

import sim
from base import cfg, guard, log, np, path, save

cells = [sim.Cell(j) for j in range(2)]
sim.h.dt = 1 / 160
sim.steps = 80
for i in range(cfg["splits"]["test"]):
    guard()
    f = path("fine", i)
    if f.exists():
        continue
    with np.load(path("test", i)) as d:
        y = np.stack([sim.solve(cells, q, d["p"])[0] for q in d["x"]])
        save(f, lambda w: np.savez_compressed(w, y=y))
log("fine", count=cfg["splits"]["test"])
