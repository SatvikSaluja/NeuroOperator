import sys

sys.path.insert(0, "phase6")
from base import cfg, np, run, save, stimulus, guard
import sim
from sim import Cell, solve, h
from stress_data import graph
from pathlib import Path


def check():
    guard()
    for f in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(f.read_text()) < 35
            and (f.parent / "status").read_text().strip() == "Discharging"
        ):
            raise SystemExit("battery")


def cells(layer):
    c = Cell(0, layer)
    if layer == "L5":
        refs = [
            c.c._nrn_sections["apical_trunk"](0.5)._ref_v,
            c.s._ref_cai,
            *[z._ref_g for z in c.syn],
        ]
        vectors = [h.Vector().record(v) for v in refs]
    for split, n in [("train", 64), ("test", 24)]:
        for i in range(n):
            check()
            f = run / f"{layer}{split}{i}.npz"
            if f.exists():
                continue
            x = np.stack([stimulus(split, 4 * i + k, 0)[0] for k in range(4)])
            p = stimulus(split, 4 * i, 0)[1]
            y = []
            states = []
            edited = []
            for u in x:
                y.append(solve([c], u[None], p[None])[0][0])
                if layer == "L5":
                    states.append(np.array([np.array(v)[20::20] for v in vectors]))
                    if split == "test":
                        edited.append(
                            solve([c], u[None], (p + [0, 0, 0.05, 0])[None])[0][0]
                        )
            save(
                f,
                lambda w: np.savez_compressed(
                    w, x=x, y=y, p=p, z=states, edited=edited
                ),
            )
        print(layer, split, flush=True)


def threshold():
    c = Cell(0, "L5")
    for i in range(24):
        check()
        f = run / f"th{i}.npz"
        if f.exists():
            continue
        p = stimulus("test", 4 * i, 0)[1]

        def step(t):
            x = np.zeros((1, 3, 128))
            x[0, 0, 12:112] = t
            return solve([c], x, p[None])[0][0]

        lo = 0
        hi = 4
        assert step(lo).max() < 0 and step(hi).max() >= 0
        for _ in range(10):
            m = (lo + hi) / 2
            if step(m).max() >= 0:
                hi = m
            else:
                lo = m
        y = np.stack([step(hi * t) for t in [0.9, 0.98, 1.02, 1.1, 1.5]])
        save(f, lambda w: np.savez(w, p=p, y=y, threshold=hi))


def setup(i, n):
    x, p, _ = map(
        np.stack,
        zip(
            *[
                stimulus("pair", 128 * i + 4 * (j // 4) + (i + j) % 4, j)
                for j in range(n)
            ]
        ),
    )
    return x, p, graph(i, "pair", n)


def feedback():
    cells = [Cell(j) for j in range(16)]
    for j in range(12):
        i = j + 500
        x, p, m = setup(i, 16)
        draws = [graph(10000 + i * 16 + k, "pair", 16) for k in range(16)]
        draws.sort(key=lambda z: (z * z.T > 0).sum())
        for arm, M, delay in [
            ("base", m, 4),
            ("few", draws[0], 4),
            ("many", draws[-1], 4),
            ("short", m, 2),
            ("long", m, 8),
            ("low", graph(i, "pair", 16, 2), 4),
            ("high", graph(i, "pair", 16, 8), 4),
        ]:
            check()
            f = run / f"fb{arm}{j}.npz"
            if f.exists():
                continue
            sim.D = delay
            y = np.stack(
                [solve(cells, x, p, True, edges=M * k)[0] for k in [1, 2, 3, 3.5, 4, 5]]
            )
            save(f, lambda w: np.savez_compressed(w, x=x, p=p, m=M, y=y, delay=delay))
        print("feedback", j, flush=True)


if __name__ == "__main__":
    if sys.argv[2] in ("L5", "L2"):
        cells(sys.argv[2])
    elif sys.argv[2] == "threshold":
        threshold()
    elif sys.argv[2] == "feedback":
        feedback()
