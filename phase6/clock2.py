"""One warm circuit per call on CPU. Exclude disk, model/cell construction and audit."""

import csv
import time

from base import cfg, guard, np, path, run, sys

n = int(sys.argv[2])
method = sys.argv[3]
if method == "sim":
    from sim import Cell, solve

    cells = [Cell(i) for i in range(n)]

    def predict(x, p):
        return solve(cells, x[0], p[0], True)[0]
else:
    from feedback2 import integrate
    from train2 import model

    ms = [model(j, "original", 11) for j in range(2)]

    def predict(x, p):
        return integrate(ms, x, p)[0]


rows = []
for i in [-1, *range(cfg["splits"]["pair"])]:
    guard()
    with np.load(path(f"n{n}", max(i, 0))) as d:
        x, p, y = d["x"][None], d["p"][None], d["standard"]
    start = time.perf_counter()
    a = predict(x, p)
    seconds = time.perf_counter() - start
    if method == "sim":
        np.testing.assert_array_equal(a, y)
    assert np.isfinite(a).all()
    if i >= 0:
        rows.append([i, seconds, np.sqrt(((a - y) ** 2).mean(-1)).mean()])
with open(run / f"{method}-{n}.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["schedule", "seconds", "rmse"])
    w.writerows(rows)
print(method, n, np.mean(rows, 0)[1:])
