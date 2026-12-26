from bench import *
from horizon_sim import Cell, sim, guard

sim.T = 2560
sim.steps = 1
c = Cell(0, "L5")
t = np.arange(sim.T) * 0.025
for start, n in [(916000, 64), (917000, 32)]:
    for i in range(start, start + n):
        f = C / f"cont-{i}.npz"
        if f.exists():
            continue
        guard()
        r = np.random.default_rng(i)
        p = r.uniform(0.85, 1.15, 4)
        x = np.zeros((2, 3, len(t)))
        for j, u in enumerate(x):
            v = (t - r.uniform(3, 10)) / r.uniform(36, 49)
            if start == 916000:
                a = v if j else np.ones_like(v)
            else:
                a = (
                    1 - abs(2 * v - 1)
                    if j
                    else 0.5 + 0.5 * np.sin(2 * np.pi * (v + 2 * v * v))
                )
            u[0] = r.uniform(0.1, 1.35) * a * ((v >= 0) & (v < 1))
            for k, m in [(1, 7), (2, 5)]:
                u[k, r.choice(np.arange(200, 2380), m, replace=False)] = (
                    r.uniform(0.002, 0.012, m) * k
                )
        y = np.stack([sim.solve([c], u[None], p[None])[0][0] for u in x])
        with f.with_suffix(".tmp").open("wb") as w:
            np.savez_compressed(w, x=x, p=p, y=y)
        f.with_suffix(".tmp").replace(f)
