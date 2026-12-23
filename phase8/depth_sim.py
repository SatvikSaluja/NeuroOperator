"""Three disjoint simulation shards for DEPTH.md."""

import sys
from pathlib import Path


if __name__ == "__main__":
    from generate import Cell, check, np, run, save, solve, stimulus

    cell = Cell(0, "L5")
    for i in range(int(sys.argv[2]), 576, 3):
        check()
        if Path("phase8/STOP").exists():
            sys.exit(75)
        path = run / f"depth{i}.npz"
        if path.exists():
            continue
        inputs = [
            stimulus(
                ("train" if i < 448 else "test"),
                (8200000 + 4 * i if i < 448 else 8300000 + 4 * (i - 448)) + j,
                0,
            )
            for j in range(4)
        ]
        x = np.stack([a[0] for a in inputs])
        p = inputs[0][1]
        y = np.stack([solve([cell], u[None], p[None])[0][0] for u in x])
        save(path, lambda f: np.savez_compressed(f, x=x, p=p, y=y))
    sys.exit()
