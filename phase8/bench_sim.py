from generate import *
import time

task = sys.argv[2]
n = int(sys.argv[3])
cells = [Cell(j) for j in range(n)]


def grid(k):
    sim.h.dt = 1 / k
    sim.steps = k // 2


for i in range(6):
    check()
    f = run / f"{task}{n}-{i}.npz"
    if f.exists():
        continue
    x, p, m = setup((800 if task == "scale" else 900) + i, n)
    if task == "scale":
        m *= 1 if i % 2 == 0 else 4
        result = dict(x=x, p=p, m=m)
        for k in [10, 20, 40, 80]:
            grid(k)
            if i == 0:
                solve(cells, x, p, True, edges=m)
            t = time.perf_counter()
            y = solve(cells, x, p, True, edges=m)[0]
            result["t" + str(k)] = time.perf_counter() - t
            result[str(k)] = y
    else:
        rng = np.random.default_rng([831205, 280, i])
        p[:, :2] = rng.uniform(0.85, 1.15, 2)
        y = solve(cells, x, p, True, edges=m)[0]
        obs = y[:, ::4] + rng.normal(0, 2, y[:, ::4].shape)
        bank = []
        for a in np.linspace(0.85, 1.15, 5):
            for b in np.linspace(0.85, 1.15, 5):
                q = p.copy()
                q[:, :2] = [a, b]
                bank.append(solve(cells, x, q, True, edges=m)[0])
        result = dict(x=x, p=p, m=m, y=y, obs=obs, bank=bank)
    save(f, lambda w: np.savez_compressed(w, **result))
    print(task, n, i, flush=True)
