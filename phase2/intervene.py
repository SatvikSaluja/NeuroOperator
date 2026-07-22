"""Post hoc matched event interventions. Operate before any integration."""

import json
import multiprocessing as mp
import resource
import time
from pathlib import Path
from unittest.mock import patch

import hnn_core as h
import numpy as np
from acquire import rows
from circuit import network
from events import events


def intervene(row):
    key, i, p, seed = row
    path = Path(f"phase2/sim/{key}_{i}.npz")
    if path.exists():
        return
    start = time.perf_counter()
    n = network(*p)
    e = events(p)
    rng = np.random.default_rng(seed)
    if key == "perm":
        for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
            e[l:r] = rng.permutation(e[l:r])
    elif key == "radius":
        from events import groups

        for group in groups(key):
            e[group] = rng.permutation(e[group])
    elif key == "round":
        e[:45] = np.rint(e[:45])
    else:
        assert key == "identity"
    orig = type(n)._instantiate_drives

    def assign(obj, tstop, n_trials=1):
        orig(obj, tstop=tstop, n_trials=n_trials)
        for drive, left, right in [("prox0", 0, 24), ("dist", 24, 45)]:
            assert len(obj.external_drives[drive]["events"][0]) == right - left
            obj.external_drives[drive]["events"][0] = [
                [float(t)] for t in e[left:right]
            ]

    with patch.object(type(n), "_instantiate_drives", assign):
        dip = h.simulate_dipole(n, tstop=80.0, dt=0.025, n_trials=1, verbose=False)[0]
    y = np.stack([dip.data[k] for k in ("L2", "L5")])
    assert np.isfinite(y).all() and np.allclose(y.sum(0), dip.data["agg"], atol=1e-12)
    for drive, left, right in [("prox0", 0, 24), ("dist", 24, 45)]:
        actual = np.array(n.external_drives[drive]["events"][0]).ravel()
        np.testing.assert_array_equal(e[left:right], actual)
    if key == "identity":
        np.testing.assert_array_equal(
            y[:, ::10], np.load(f"phase2/sim/test_{i}.npz")["y"]
        )
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        p=p,
        e=e,
        y=y[:, ::10],
        seconds=time.perf_counter() - start,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    tmp.replace(path)


if __name__ == "__main__":
    cases = [
        (k, i, p, 596 + i)
        for key, i, p, s in rows("hold")
        if key == "test"
        for k in (["identity", "perm", "round"] if i < 3 else ["perm", "round"])
    ]
    Path("phase2/intervene.json").write_text(json.dumps(cases))
    with mp.get_context("spawn").Pool(5) as pool:
        pool.map(intervene, cases)
    orig = np.stack(
        [np.load(f"phase2/sim/test_{i}.npz")["y"][:, :320:4] for i in range(64)]
    )
    for key in ["perm", "round"]:
        q = np.stack(
            [np.load(f"phase2/sim/{key}_{i}.npz")["y"][:, :320:4] for i in range(64)]
        )
        for k in ["agg", 0, 1]:
            y = orig.sum(1) if k == "agg" else orig[:, k]
            other = q.sum(1) if k == "agg" else q[:, k]
            ds = np.mean((y - other) ** 2, 1) * 0.5
            den = np.mean(y * y + other * other, 1) * 0.5
            idx = np.random.default_rng(901).integers(0, 64, (3000, 64))
            print(
                key,
                k,
                "distance",
                np.mean(np.linalg.norm(y - other, axis=1) / np.linalg.norm(y, axis=1)),
                "paired half MSE ratio",
                ds.mean() / den.mean(),
                np.quantile(ds[idx].mean(1) / den[idx].mean(1), [0.025, 0.975]),
            )
