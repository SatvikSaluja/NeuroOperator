import sys

sys.path.insert(0, "phase8")
from generate import Cell, check, np, run, save, solve, stimulus

cell = Cell(0, "L5")
for i in range(448, 576):
    check()
    path = run / f"long9{i}.npz"
    if path.exists():
        continue
    u = [stimulus("test", 8400000 + 4 * (i - 448) + j, 0) for j in range(4)]
    x = np.stack([a[0] for a in u])
    p = u[0][1]
    y = np.stack([solve([cell], a[None], p[None])[0][0] for a in x])
    save(path, lambda f: np.savez_compressed(f, x=x, y=y, p=p))
