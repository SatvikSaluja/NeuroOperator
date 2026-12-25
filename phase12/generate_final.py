import sys

sys.path.insert(0, "phase10")
t = int(sys.argv.pop())
from horizon_sim import Cell, sim, np, trajectory, guard, Path

sim.T = 128
c = Cell(t % 2, ["L2", "L5"][t // 2])
for i in range(870001, 870129):
    guard()
    f = Path(f"phase12/cache/{t}-{i}.npz")
    if f.exists():
        continue
    p = np.random.default_rng(i).uniform(0.85, 1.15, 4)
    x = np.stack(
        [
            trajectory(np.random.default_rng([i, k]), fam)[:, :128]
            for k, fam in enumerate(["step", "ramp", "noise", "synaptic"])
        ]
    )
    y = np.stack([sim.solve([c], u[None], p[None])[0][0] for u in x])
    with f.with_suffix(".tmp").open("wb") as z:
        np.savez_compressed(z, x=x, p=p, y=y)
    f.with_suffix(".tmp").replace(f)
