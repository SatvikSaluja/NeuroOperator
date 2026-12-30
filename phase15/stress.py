from common import *
import sys

sys.path.insert(0, "phase14/fitting")
from physical import Cell

c = Cell()
from sim import Cell as Single

basket = Single(1, "L5")
s = c.sim
s.steps = 20


# An initialization handler changes initial voltages before mechanism INITIAL blocks.
def reset():
    for section in c.c.c._nrn_sections.values():
        for seg in section:
            seg.v = -60


for i in range(1000, 1016):
    f = C / f"stress{i}.npz"
    if f.exists():
        continue
    guard()
    _, b = anchor(i, 10)
    handler = s.h.FInitializeHandler(0, reset)
    start = c.solve(b, protocol())
    del handler
    base = c.solve(b, protocol())
    if (C / f"hnn-{i}-0.5-64.npz").exists():
        np.testing.assert_allclose(
            base, np.load(C / f"hnn-{i}-0.5-64.npz")["obs"], atol=1e-5, rtol=0
        )
    assert abs(base[0, 0] - start[0, 0]) > 0.05
    p = 0.85 + 0.3 * b
    x = np.zeros((1, 3, 128))
    if "orig" not in globals():
        orig = basket.s.hh2.gl
    basket.s.hh2.gl = p[2] * orig
    s.T = 128
    out = []
    for u in protocol():
        x[0, 0] = u
        out.append(s.solve([basket], x, np.array([[1.0, 1.0, p[0], p[1]]]))[0][0])
    save(f, base=base, start=start, basket=out)
    print(i, flush=True)
