from generate import *
import time

sim.T = 512
cells = [Cell(j) for j in range(16)]
for i in [-1, *range(24)]:
    check()
    f = run / f"continuous{i}.npz"
    if f.exists():
        continue
    d = np.load(f"phase6/check-v1/data/duration16-{max(0, i):04}.npz")
    x, p, m = d["x"], d["p"], d["weak_m"]
    t = time.perf_counter()
    y = solve(cells, x, p, True, edges=m)[0]
    seconds = time.perf_counter() - t
    np.testing.assert_array_equal(d["weak"], y)
    if i >= 0:
        save(f, lambda w: np.savez(w, seconds=seconds))
