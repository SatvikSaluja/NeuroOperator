import sys

sys.path.insert(0, "phase6")
from base import run, np, stimulus, save, guard
from sim import Cell, solve

cell = Cell(0, "L5")
sections = [(k, z, z.L, z.nseg) for k, z in cell.c._nrn_sections.items() if k != "soma"]
channels = [(s, s.gbar_ca, s.gbar_cat) for _, z, _, _ in sections for s in z]
assert channels and all(c > 0 and t > 0 for _, c, t in channels)
base = cell.s.gbar_ca, cell.s.gbar_cat
for i in range(32, 64):
    guard()
    f = run / f"ca{i}.npz"
    if f.exists():
        continue
    a = np.random.default_rng([73771, 85, i]).uniform(0.85, 1.15, 2)
    for name, z, L, n in sections:
        z.L = L * a[int("basal" in name)]
        assert z.nseg == n
    x = np.stack([stimulus("test", 4 * i + k, 0)[0] for k in range(4)])
    p = stimulus("test", 4 * i, 0)[1]
    ys = []
    for gain in [1, 0]:
        for s, c, t in channels:
            s.gbar_ca = c * gain
            s.gbar_cat = t * gain
        assert (cell.s.gbar_ca, cell.s.gbar_cat) == base
        ys.append(np.stack([solve([cell], u[None], p[None])[0][0] for u in x]))
        assert all(
            s.gbar_ca == c * gain and s.gbar_cat == t * gain for s, c, t in channels
        )
    save(f, lambda w: np.savez(w, x=x, p=p, y=ys, a=a))
