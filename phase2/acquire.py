import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import hnn_core as h
import numpy as np
from circuit import network
from events import events
from scipy.stats import qmc


def run(row):
    key, i, p, ds = row
    path = Path(f"phase2/sim/{key}_{i}.npz")
    if path.exists():
        with np.load(path) as f:
            assert np.array_equal(p, f["p"]) and int(f["ds"]) == ds
        return
    start = time.perf_counter()
    n = network(*p)
    n.external_drives["dist"]["event_seed"] = int(ds) + 500
    n._instantiate_drives(n_trials=1, tstop=80.0)
    e = events(p, ds)
    for k, off in [("prox0", 0), ("dist", 24), ("prox1", 45)]:
        if k in n.external_drives:
            times = [v[0] if v else -1000 for v in n.external_drives[k]["events"][0]]
            np.testing.assert_array_equal(times, e[off : off + len(times)])
    pre = time.perf_counter() - start
    dip = h.simulate_dipole(n, tstop=80.0, dt=0.025, n_trials=1, verbose=False)[0]
    y = np.stack([dip.data[k] for k in ("L2", "L5")])
    assert np.isfinite(y).all() and np.allclose(y.sum(0), dip.data["agg"], atol=1e-12)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        y=y[:, ::10],
        p=p,
        ds=ds,
        e=e,
        pre=pre,
        seconds=time.perf_counter() - start,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    tmp.replace(path)


def rows(stage):
    if stage == "pilot":
        for i in range(24):
            p = np.load(f"data/id_{i}.npz")["params"].tolist()
            s = int(p[4])
            r = int(np.load(f"data/seed_{i}.npz")["params"][4])
            yield "cross01", i, p, r
            yield "cross10", i, p[:4] + [r, 0], s
            if i < 3:
                yield "check", i, p, s
        return
    for j, (key, size) in enumerate(
        [
            ("grow", 768),
            ("det", 256),
            ("test", 64),
            ("cal", 64),
            ("repeat", 32),
            ("late", 32),
            ("double", 32),
            ("high", 32),
            ("valid", 48),
        ]
    ):
        if stage == "train" and j > 1 or stage == "hold" and j < 2:
            continue
        x = (
            qmc.Sobol(4, seed=684 + j).random_base2(10)
            if j < 2
            else np.random.default_rng(900 + (2 if j == 4 else j)).random((size, 4))
        )
        for i, (a, b, t, d) in enumerate(x[:size]):
            for l in range(7 if j == 4 else 1):
                s = (
                    99999
                    if key == "det"
                    else 200000000 + j * 20000000 + 4096 * (7 * i + l)
                )
                p = [
                    0.6 + 0.8 * a + 0.8 * (j == 7),
                    0.6 + 0.8 * b,
                    22 + 8 * t + 13 * (j == 5),
                    47 + 10 * d,
                    s,
                    int(j == 6),
                ]
                yield key + str(l) if j == 4 else key, i, p, s


if __name__ == "__main__":
    import sys

    stage = sys.argv[1]
    items = list(rows(stage))
    Path(f"phase2/{stage}.json").write_text(json.dumps(items))
    start = time.perf_counter()
    with mp.get_context("spawn").Pool(6, maxtasksperchild=160) as pool:
        for i, _ in enumerate(pool.imap(run, items)):
            if i % 64 == 0 or i == len(items) - 1:
                print(
                    json.dumps(
                        {
                            "stage": stage,
                            "count": i + 1,
                            "wall": time.perf_counter() - start,
                        }
                    ),
                    flush=True,
                )
