"""A disjoint clock-transfer experiment linked to none of the training schedules."""

import json, time
import numpy as np
from functools import lru_cache
from common import ROOT, STORE
from protocol import ARCHIVE, persist
from runner import run_jobs
from solver_inputs import external

D = STORE.parent / "reference_v1"


@lru_cache(maxsize=1)
def design():
    z = json.loads((ROOT / "NUMERICS_BUDGET.json").read_text())
    n = z["independent_reference_schedules"]
    p = np.random.default_rng(z["seed"]).uniform(size=(n, 4)) * [0.8, 0.8, 8, 10] + [
        0.6,
        0.6,
        22,
        47,
    ]
    return dict(
        grids=z["reference_grids"],
        schedules=np.c_[
            p, z["event_seed0"] + 4096 * np.arange(n), np.zeros(n)
        ].tolist(),
    )


def file(i, n):
    return D / f"{i:03}-{n}.npz"


def simulate(job):
    from circuit import network, h

    i, n = job
    p = np.array(design()["schedules"][i])
    now = time.monotonic()
    net = network(*p)
    d = h.simulate_dipole(net, tstop=80, dt=1.0 / n, n_trials=1, verbose=False)[0]
    y = np.stack([d.data[k][::n][:80] for k in ["L2", "L5"]])
    s = time.monotonic() - now
    np.testing.assert_allclose(d.times[::n], np.arange(81), rtol=0, atol=1e-7)
    np.testing.assert_allclose(d.data["agg"][::n][:80], y.sum(0), atol=1e-12)
    assert np.isfinite(y).all()
    g = np.array(net.cell_response.spike_gids[0], "i2")
    t = np.asarray(net.cell_response.spike_times[0])
    e = external(p, "base")
    np.testing.assert_array_equal(t[g >= 24], e[g[g >= 24] - 24])
    dest = file(i, n)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, n=n, p=p, gids=g, times=t, events=e, seconds=s, y=y)
    dest.with_suffix(".tmp").replace(dest)


def main():
    D.mkdir(parents=True, exist_ok=True)
    persist(ARCHIVE / "reference_schedules.json", design())
    tasks = [
        (i, n) for i in range(len(design()["schedules"])) for n in design()["grids"]
    ]
    assert len(tasks) == 320
    run_jobs(
        "grid_transfer",
        tasks,
        simulate,
        lambda j: file(*j).is_file(),
        maxworkers=1,
        max_seconds=3400,
    )


if __name__ == "__main__":
    import sys

    if "--plan" in sys.argv:
        persist(ARCHIVE / "reference_schedules.json", design())
    else:
        main()
