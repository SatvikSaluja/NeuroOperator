"""Common random numbers across fidelity, recipient and circuit changes."""

import json
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
from circuit import h, network
from design import settings
from events import events
from hnn_core import cell

root = Path("phase4")
test = np.loadtxt(root / "test.csv", delimiter=",")


def jobs():
    for i, p in enumerate(test):
        for tag, d in [("fine", 0.025), ("low", 0.05), ("fast", 0.0625)]:
            yield tag, i, p, d
            yield tag + "swap", i, p, d
            if i < 12:
                for j, delta in enumerate(
                    [[0.04, 0], [-0.04, 0], [0, 0.04], [0, -0.04]]
                ):
                    q = p.copy()
                    q[:2] += delta
                    yield tag + str(j), i, q, d
    for k in ["fit", "val"]:
        for i, p in enumerate(settings(k)[:256]):
            yield "fast" + k, i, p, 0.0625
    for i, p in enumerate(test[:12]):
        for tag in ["silent", "short", "flat", "delay", "slow"]:
            for s in ["", "swap"]:
                yield tag + s, i, p, 0.05
        for j, (a, b) in enumerate(np.ndindex(4, 4)):
            yield "bank", 16 * i + j, [0.7 + 0.2 * a, 0.7 + 0.2 * b, *p[2:]], 0.05


def run(job):
    tag, i, p, d = job
    path = root / f"data/{tag}_{i}.npz"
    if path.exists():
        with np.load(path) as data:
            np.testing.assert_allclose(data["p"], p, atol=1e-8, rtol=0)
            assert d == data["dt"]
        return
    start = time.perf_counter()
    n = network(*p)
    kind = tag.removesuffix("swap")
    if kind == "silent":
        for row in n.connectivity:
            if row["src_type"] in n.cell_types:
                row["nc_dict"]["A_weight"] = 0.0
    if kind in ["short", "slow"]:
        for typ in n.cell_types.values():
            for rec, v in typ["cell_object"].synapses.items():
                if kind == "short" and rec in ["nmda", "gabab"]:
                    v.update(tau1=0.5, tau2=5.0)
                if kind == "slow" and rec in ["ampa", "gabaa"]:
                    v.update(tau1=1.0, tau2=20.0)
    gaussian = cell._get_gaussian_connection

    def kernel(src, dst, nc, inplane_distance):
        w, delay = gaussian(src, dst, nc, inplane_distance)
        return (
            nc["A_weight"] if kind == "flat" else w,
            nc["A_delay"] if kind == "delay" else delay,
        )

    e = events(p)
    if tag.endswith("swap"):
        rng = np.random.default_rng(44400 + i)
        for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
            e[l:r] = rng.permutation(e[l:r])
    init = type(n)._instantiate_drives

    def assign(obj, tstop, n_trials):
        init(obj, tstop, n_trials)
        for name, l, r in [("prox0", 0, 24), ("dist", 24, 45)]:
            a = obj.external_drives[name]["events"][0]
            if tag.endswith("swap"):
                a[:] = [[float(t)] for t in e[l:r]]
            np.testing.assert_array_equal(np.array(a).ravel(), e[l:r])

    with (
        patch.object(type(n), "_instantiate_drives", assign),
        patch.object(cell, "_get_gaussian_connection", kernel),
    ):
        dip = h.simulate_dipole(n, tstop=80.0, dt=d, n_trials=1, verbose=False)[0]
    y = np.stack([dip.data[k][:: round(1 / d)][:80] for k in ["L2", "L5"]])
    assert np.isfinite(y).all()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        y=y,
        e=e,
        p=p,
        dt=d,
        seconds=time.perf_counter() - start,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    tmp.replace(path)


if __name__ == "__main__":
    rows = (
        list(jobs())
        if len(sys.argv) == 1
        else json.loads((root / "replay.json").read_text())
    )
    with get_context("spawn").Pool(2, maxtasksperchild=128) as pool:
        for i, _ in enumerate(pool.imap(run, rows)):
            if i % 32 == 0:
                print(i, len(rows), flush=True)
