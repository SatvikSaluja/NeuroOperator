"""Change a conductance between bins 31 and 32, after 640 NEURON steps."""

from generate import Cell, check, h, np, run, save, sim, solve

cell = Cell(0, "L5")
assert sim.steps == 20 and h.dt == 0.025


class Intervention:
    def __init__(self, gain):
        self.ticks = 0
        self.gain = gain

    def __getattr__(self, name):
        return getattr(h, name)

    def fadvance(self):
        if self.ticks == 32 * sim.steps:
            assert abs(h.t - 16) < 1e-7
            cell.s.hh2.gnabar = cell.g[0] * (self.gain + 0.05)
        h.fadvance()
        self.ticks += 1


for i in range(24):
    check()
    f = run / f"switch{i}.npz"
    if f.exists():
        continue
    d = np.load(run / f"L5test{i}.npz")
    ys = []
    for x, y in zip(d["x"], d["y"]):
        args = ([cell], x[None], d["p"][None])
        base = solve(*args)[0][0]
        np.testing.assert_allclose(base, y, atol=1e-6, rtol=0)
        try:
            sim.h = Intervention(d["p"][2])
            v = solve(*args)[0][0]
            assert sim.h.ticks == 2560
        finally:
            sim.h = h
        np.testing.assert_array_equal(v[:32], base[:32])
        ys.append(v)
    save(f, lambda w: np.savez_compressed(w, y=ys))
