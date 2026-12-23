from generate import *

cells = [Cell(i) for i in range(16)]
for s in [11, 29, 67]:
    for i, est in enumerate(np.load(run / f"inverse-est{s}.npz")["refined"]):
        check()
        f = run / f"replay{i}-{s}.npz"
        if f.exists():
            continue
        d = np.load(run / f"inverse16-{i}.npz")
        ys = []
        for v in est:
            p = d["p"]
            p[:, :2] = v
            ys.append(solve(cells, d["x"], p, True, edges=d["m"])[0])
        save(f, lambda w: np.savez(w, a=ys))
