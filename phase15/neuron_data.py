from common import *
import sys

sys.path.insert(0, "phase14/fitting")
from physical import Cell

c = Cell()
slot = int(os.getenv("SLOT", 0))


def run(p, x, dt=0.5):
    guard()
    c.sim.steps = round(dt / 0.025)
    return c.solve(p, x)


p, e, idx = train(10)
X = protocol()
for i in range(slot, 512, 4):
    f = C / f"hnn-train{i}.npz"
    if f.exists():
        continue
    y = np.stack(
        [run(a, X[idx[i] : idx[i] + 1])[0] for a in [p[i], p[i] + e[i], p[i] - e[i]]]
    )
    assert np.isfinite(y).all()
    save(f, y=y)
    if i % 64 == slot:
        print(f, flush=True)
    if os.getenv("PILOT"):
        sys.exit()
for i in [*range(16), *range(1000, 1024), *range(2000, 2016)][slot::4]:
    a, b = anchor(i, 10)
    for dt, H in [(0.5, 64)] + (
        [(t, 64) for t in [0.125, 0.25, 1.0]]
        + [(0.5, t) for t in [128, 256, 512, 1024]]
        if 1000 <= i < 1004
        else []
    ):
        f = C / f"hnn-{i}-{dt}-{H}.npz"
        if f.exists():
            continue
        x = protocol(dt, H)

        def sim(q):
            return run(q, x, dt)

        J = np.stack(
            [(sim(a + h) - sim(a - h)) / 0.002 for h in 0.001 * np.eye(10)], -1
        )
        save(f, J=J, y=sim(a), obs=sim(b))
        print(f, flush=True)
