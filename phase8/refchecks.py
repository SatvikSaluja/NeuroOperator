from generate import *
import time

task = sys.argv[2]
if task == "clock":
    cells = [Cell(i) for i in range(128)]
    sim.h.dt = 0.1
    sim.steps = 5
    for line in sys.stdin:
        check()
        d = np.load(run / f"scale128-{int(line)}.npz")
        x, p, m = d["x"], d["p"], d["m"]
        t = time.perf_counter()
        a = solve(cells, x, p, True, edges=m)[0]
        dt = time.perf_counter() - t
        np.testing.assert_array_equal(d["10"], a)
        print(dt, flush=True)
else:
    cells = [Cell(i) for i in range(16)]
    for i in range(6):
        check()
        f = run / f"jac{i}.npz"
        if f.exists():
            continue
        d = np.load(run / f"inverse16-{i}.npz")
        vals = []
        for j in [0, 1]:
            for h in [-0.001, 0.001]:
                p = d["p"]
                p[:, j] += h
                vals.append(solve(cells, d["x"], p, True, edges=d["m"])[0])
        save(f, lambda w: np.savez(w, y=vals))
