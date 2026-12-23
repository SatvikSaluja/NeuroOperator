import sys, pathlib

sys.path.insert(0, "phase6")
from base import cfg, stimulus, np, save, guard, run
from sim import Cell, solve

layer = sys.argv[2]
cell = Cell(0, layer)
for split in ["test"] if layer == "L2" else ["train", "cal", "test"]:
    for i in range(cfg["splits"][split]):
        guard()
        f = run / f"{layer}-{split}-{i}.npz"
        if f.exists():
            continue
        x = np.stack([stimulus(split, 4 * i + k, 0)[0] for k in range(4)])
        p = stimulus(split, 4 * i, 0)[1]
        y = np.stack([solve([cell], u[None], p[None])[0][0] for u in x])
        save(f, lambda w: np.savez_compressed(w, x=x, p=p, y=y))
    print(layer, split, flush=True)
