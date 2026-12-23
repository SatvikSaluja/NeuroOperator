import sys

sys.path.insert(0, "phase6")
from base import run, root, np, save
import sim

cells = [sim.Cell(i) for i in range(16)]
for i in range(24):
    f = run / f"topo{i}.npz"
    if f.exists():
        continue
    d = np.load(root / f"stress-v1/data/general16-{i:04}.npz")
    out = {}
    for k in ["low", "base", "high", "short", "long"]:
        sim.D = {"short": 2, "long": 8}.get(k, 4)
        out[k] = sim.solve(cells, d["x"], d["p"], True, edges=4 * d[k + "_m"])[0]
    save(f, lambda w: np.savez_compressed(w, **out))
