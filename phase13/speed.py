from bench import *
import multiprocessing as mp
from contextlib import nullcontext


def init():
    global c, h, cv
    from horizon_sim import Cell, sim

    c = Cell(0, "L5")
    h = sim.h
    cv = h.CVode()


def solve(args):
    x, p, k = args
    variable = k.startswith("cv")
    cv.active(int(variable))
    if variable:
        cv.atol(float(k[2:]))
    else:
        h.dt = float(k)
    c.s.hh2.gnabar, c.s.hh2.gkbar = c.g * p[2:]
    c.cl.amp = 0
    h.finitialize(-65)
    v = np.empty(x.shape[1])
    for j, (u, e, i) in enumerate(x.T):
        if u != c.cl.amp:
            c.cl.amp = u
            if variable:
                cv.re_init()
        for a, w in enumerate((e, i)):
            if w:
                c.nc[a].weight[0] = w * p[a]
                c.nc[a].event(h.t)
        if variable:
            cv.solve((j + 1) * 0.5)
        elif k == "0.2":
            h.dt = 0.2
            h.fadvance()
            h.fadvance()
            h.dt = 0.1
            h.fadvance()
        else:
            for _ in range(round(0.5 / float(k))):
                h.fadvance()
        v[j] = c.s.v
    assert np.isfinite(v).all()
    return v


def store(a, **kw):
    with a.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **kw)
    a.with_suffix(".tmp").replace(a)


def timed(a, fn, n):
    if a.exists():
        return
    fn()
    ts = []
    for _ in range(10):
        start = time.perf_counter()
        v = fn()
        ts.append((time.perf_counter() - start) / n)
    store(a, v=v[:8], times=ts)
    print(a, np.median(ts), flush=True)


def encode(x, p, t=2):
    u = np.zeros_like(x)
    grid = np.arange(x.shape[-1]) * 0.5
    for j, z in enumerate(x):
        u[j, 0] = np.interp(grid, grid, z[0])
    i, k, q = np.nonzero(x[:, 1:])
    pos = grid[q] * 2
    left = pos.astype(int)
    frac = pos - left
    for d, w in [(0, 1 - frac), (1, frac)]:
        np.add.at(
            u, (i, k + 1, np.minimum(left + d, len(grid) - 1)), w * x[i, k + 1, q]
        )
    return features(u, p, t)


if __name__ == "__main__":
    cpus, mode = sys.argv[1:]
    sys.argv = sys.argv[:1]
    n = int(cpus)
    os.sched_setaffinity(0, range(n))
    if mode == "sim":
        from horizon_sim import trajectory, guard

        if n == 1:
            init()
        with mp.Pool(n, initializer=init) if n > 1 else nullcontext() as pool:
            for l in (64, 256, 512):
                x = np.stack(
                    [
                        trajectory(
                            np.random.default_rng([913000 + j, 1]),
                            ["step", "ramp", "noise", "synaptic"][j % 4],
                        )[:, : l * 2]
                        for j in range(8)
                    ]
                )
                p = np.stack(
                    [
                        np.random.default_rng(913000 + j).uniform(0.85, 1.15, 4)
                        for j in range(8)
                    ]
                )
                store(C / f"input{l}.npz", x=x, p=p)
                for k in ("0.025", "0.05", "0.1", "0.2", "cv1e-3", "cv1e-5"):
                    guard()

                    def run():
                        tasks = [(u, q, k) for u, q in zip(x, p)]
                        return np.stack(
                            list(map(solve, tasks))
                            if not pool
                            else pool.map(solve, tasks)
                        )

                    timed(C / f"s-{n}-{l}-{k}.npz", run, 8)
    else:
        from train import torch, guard

        torch.set_num_threads(n)
        torch.set_grad_enabled(False)
        for s in (11, 29, 67):
            m = model(s)
            for l in (64, 256, 512):
                z = np.load(C / f"input{l}.npz")
                for b in (1, 4, 16, 64, 256):
                    guard()
                    ii = np.arange(max(b, 8)) % 8
                    x, p = z["x"][ii], z["p"][ii]

                    def run():
                        return np.vstack(
                            [
                                m(encode(x[i : i + b], p[i : i + b])).numpy() * 30 - 65
                                for i in range(0, len(x), b)
                            ]
                        )

                    timed(C / f"g-{n}-{l}-{b}-{s}.npz", run, len(x))
