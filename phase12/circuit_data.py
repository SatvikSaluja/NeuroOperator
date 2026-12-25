from stats12 import *
import sys, os

sys.path.insert(0, "phase10")
from horizon_sim import sim, trajectory, guard, Cell

kind = os.environ["PART"]
families = ["step", "ramp", "noise", "synaptic"]


def store(f, **kw):
    with f.with_suffix(".tmp").open("wb") as z:
        np.savez_compressed(z, **kw)
    f.with_suffix(".tmp").replace(f)


if kind in ["0", "1"]:
    t = int(kind)
    c = Cell(t)
    sim.T = 512
    for i in range(68000, 68064):
        guard()
        f = C / f"adapt-{t}-{i}.npz"
        if f.exists():
            continue
        p = np.random.default_rng(i).uniform(0.85, 1.15, 4)
        x = np.stack(
            [
                trajectory(np.random.default_rng([i, k]), fam)[:, :512]
                for k, fam in enumerate(families)
            ]
        )
        store(
            f, p=p, x=x, y=np.stack([sim.solve([c], u[None], p[None])[0][0] for u in x])
        )
else:
    cells = [Cell(t) for t in range(16)]
    for i in range(int(kind) - 2, 64, 3):
        guard()
        f = C / f"sweep-{i}.npz"
        if f.exists():
            continue
        root = Path("phase6/stress-v1/data")
        with (
            np.load(root / f"test16-{i:04}.npz") as d,
            np.load(root / f"mid16-{i:04}.npz") as mid,
        ):
            x, p, a = d["x"], d["p"], d["1.0_m"]
            assert np.array_equal(x, mid["x"]) and np.array_equal(p, mid["p"])
            sim.T = 128
            ys = []
            for g in np.arange(1, 4.1, 0.5):
                z = mid if g in [2.5, 3, 3.5] else d
                if g == 1.5:
                    ys.append(sim.solve(cells, x, p, True, edges=a * g)[0])
                else:
                    assert np.allclose(a * g, z[str(g) + "_m"])
                    ys.append(z[str(g)])
            extra = {}
            if i < 8:
                u = np.stack(
                    [
                        trajectory(
                            np.random.default_rng([69000 + i, j]), families[(i + j) % 4]
                        )
                        for j in range(16)
                    ]
                )
                u[:, :, :128] = x
                sim.T = 1024
                y = sim.solve(cells, u, p, True, edges=a)[0]
                np.testing.assert_allclose(y[:, :128], ys[0], atol=1e-5)
                extra = dict(u=u, long=y)
            store(f, x=x, p=p, a=a, y=ys, **extra)
