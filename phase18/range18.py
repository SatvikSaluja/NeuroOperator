from common18 import *

slot = int(sys.argv.pop())
sys.path.insert(0, "phase14/fitting")
from physical import Cell

c = Cell()
c.sim.h.dt = 0.025
c.sim.steps = 20
for r, z in list(cells())[:3]:
    d = r["donor"]
    p = np.load(C / f"hnnfit{d}.npz")["p"]
    a = z["a"][:3].max()

    def run(q, n):
        guard()
        x = np.zeros((1, n))
        x[0, 16:] = a
        v = c.solve(0.5 + q / 0.3, x)[0]
        return v - v[:15].mean()

    for k in range(slot, 30, 2):
        dest = C / f"range{d}-{k}.npz"
        if dest.exists():
            continue
        n = 2016 if k % 10 == 5 else 512
        q = p.copy()
        q[k] = -0.15
        low = run(q, n)
        q[k] = 0.15
        high = run(q, n)
        save(dest, low=low, high=high)
    if slot == 0:
        save(C / f"origin{d}.npz", v=run(p, 512))
    print(d, slot, flush=True)
