from bench import *
from horizon_sim import Cell, sim, guard

sim.T = 128
c = Cell(0, "L5")
u = np.arange(128) / 128
for i in range(914000, 914032):
    f = C / f"chirp-{i}.npz"
    if f.exists():
        continue
    guard()
    r = np.random.default_rng(i)
    p = r.uniform(0.85, 1.15, 4)
    x = np.zeros((3, 128))
    x[0] = r.uniform(0.08, 1.4) * (0.5 + 0.5 * np.sin(2 * np.pi * (u + 2.5 * u**2)))
    y = sim.solve([c], x[None], p[None])[0][0]
    with f.with_suffix(".tmp").open("wb") as w:
        np.savez(w, x=x, p=p, y=y)
    f.with_suffix(".tmp").replace(f)
