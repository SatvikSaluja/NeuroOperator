"""Separate fidelity to the original 0.025 ms output from numerical convergence.

No fitting or choice of model uses these comparison trajectories. The clinical
or biological adequacy of the equations is outside this experiment.
"""

import time
import numpy as np
from common import STORE, LOG, path, atomic, lock, log
from hybrid import guard
from plan import load, parameters
from runner import run_jobs
from solver_inputs import external

ROOT = STORE.parent / "resolution_v1"
GRIDS = [18, 22, 24, 28, 35, 36, 38, 39, 41, 45, 60, 80, 120, 160]
ALREADY = [16, 20, 25, 30, 32, 40]
FOUR = ["a+", "a-", "b+", "b-"]


def source(i, n, v):
    return path("val", i, n, v) if n in ALREADY else ROOT / f"{i:04}-{n}-{v}.npz"


def ready(job):
    return source(*job).exists()


def solve(job):
    from circuit import network, h

    i, n, v = job
    p = parameters(model(), ("val", i, n, v))
    start = time.monotonic()
    net = network(*p)
    d = h.simulate_dipole(net, tstop=80.0, dt=1 / n, n_trials=1, verbose=False)[0]
    y = np.stack([d.data[k][::n][:80] for k in ["L2", "L5"]])
    duration = time.monotonic() - start
    np.testing.assert_allclose(d.times[::n], np.arange(81), atol=2.0e-8, rtol=0.0)
    np.testing.assert_allclose(d.data["agg"][::n][:80], y.sum(0), atol=1.0e-12)
    assert np.isfinite(y).all() and y.shape == (2, 80)
    g = np.array(net.cell_response.spike_gids[0], "i2")
    t = np.asarray(net.cell_response.spike_times[0])
    e = external(p, v)
    np.testing.assert_array_equal(t[g >= 24], e[g[g >= 24] - 24])
    if n in ALREADY:
        with np.load(path("val", i, n, v)) as z:
            np.testing.assert_array_equal(z["y"], y)
        return
    target = source(i, n, v)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, y=y, n=n, p=p, variant=v, times=t, gids=g, events=e, seconds=duration
        )
    tmp.replace(target)


from functools import lru_cache


@lru_cache(maxsize=1)
def model():
    return load()


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    tasks = [(i, n, "base") for i in range(128) for n in [80, 160, 60, 120]]
    tasks += [(i, n, v) for i in range(32) for n in [80, 160] for v in FOUR]
    tasks += [(i, n, "base") for i in range(128) for n in GRIDS[:-4]]
    assert len(tasks) == 2048
    atomic(LOG / "resolution_jobs.json", tasks)
    if not (LOG / "resolution_pilot.json").exists():
        tic = time.monotonic()
        for j in [(0, 40, "base"), (0, 80, "base"), (0, 160, "base"), (0, 39, "base")]:
            if j[1] == 40 or not ready(j):
                solve(j)
        atomic(
            LOG / "resolution_pilot.json",
            dict(seconds=time.monotonic() - tic, exact_replay=True),
        )
    # This process has one solver slot while the adaptive library is being
    # generated. Use the second slot after the latter reports completion.
    first = tasks[:256]
    run_jobs(
        "resolution_pilot_group", first, solve, ready, maxworkers=1, max_seconds=1300
    )
    import json

    done = json.loads((LOG / "adaptive_data.json").read_text()).get("complete", False)
    run_jobs(
        "resolution", tasks, solve, ready, maxworkers=2 if done else 1, max_seconds=4700
    )


if __name__ == "__main__":
    with lock("grid_comparison"):
        run()
