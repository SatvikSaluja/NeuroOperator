"""Pinned Jones circuit. Each record depends on exactly one integration."""

import time
from unittest.mock import patch

import numpy as np
from circuit import h, network
from events import events
from hnn_core.network_builder import NetworkBuilder

GROUPS = [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]


def solve(p, n, variant="base"):
    start = time.perf_counter()
    net = network(*p)
    if variant in ("nmda", "gabab"):
        for row in net.connectivity:
            if row["receptor"] == variant:
                row["nc_dict"]["A_weight"] *= 1.15
    expected = events(p)
    orig = type(net)._instantiate_drives
    aggregate = NetworkBuilder.aggregate_data
    cells = {}

    def assign(obj, tstop, n_trials):
        orig(obj, tstop, n_trials)
        rng = np.random.default_rng(int(p[4]) + 345)
        if variant == "swap":
            for l, r in GROUPS:
                expected[l:r] = rng.permutation(expected[l:r])
        for name, l, r in [("prox0", 0, 24), ("dist", 24, 45)] + (
            [("prox1", 45, 69)] if p[5] else []
        ):
            a = obj.external_drives[name]["events"][0]
            if variant == "swap":
                a[:] = [[float(t)] if t > 0 else [] for t in expected[l:r]]
            np.testing.assert_array_equal(
                [v[0] if len(v) else -1000.0 for v in a], expected[l:r]
            )

    def capture(obj, n_samples):
        for c in obj._cells:
            if hasattr(c, "dipole"):
                cells[c.gid] = c.dipole.as_numpy().copy()
        return aggregate(obj, n_samples)

    with (
        patch.object(type(net), "_instantiate_drives", assign),
        patch.object(NetworkBuilder, "aggregate_data", capture),
    ):
        dip = h.simulate_dipole(
            net, tstop=80.0, dt=1 / n, n_trials=1, record_vsec="soma", verbose=False
        )[0]
    elapsed = time.perf_counter() - start
    # Keep the native-resolution layers. Each sub-ms grid includes exact 1 ms times.
    stride = n // 5 if n % 5 == 0 else n // 4
    grid = slice(0, 80 * n, stride)
    native = np.stack([dip.data[k][:-1] for k in ["L2", "L5"]])
    assert native.shape == (2, n * 80)
    np.testing.assert_allclose(dip.times[::n], np.arange(81), atol=1e-8, rtol=0)
    np.testing.assert_allclose(native.sum(0), dip.data["agg"][:-1], atol=1e-12)
    assert sorted(cells) == list(range(3, 12)) + list(range(15, 24))
    cell = np.stack([cells[i][grid] for i in sorted(cells)]).reshape(2, 9, -1) * 1e-6
    # Equal share of the known HNN baseline per cell, never use another fidelity here.
    offset = np.stack(
        [
            np.full(len(dip.times[grid]), 0.0443),
            np.where(
                dip.times[grid] <= 37.0,
                -49.0502,
                0.0034770508 * dip.times[grid] - 51.231085,
            ),
        ]
    )
    cell -= offset[:, None] * 1e-6
    np.testing.assert_allclose(cell.sum(1), native[:, ::stride], atol=1e-12)
    res = net.cell_response
    volt = np.stack([res.vsec[0][gid]["soma"][grid] for gid in range(24)])
    assert (
        np.isfinite(volt).all()
        and np.isfinite(native).all()
        and np.isfinite(cell).all()
    )
    return {
        "y": native[:, ::n].copy(),
        "native": native.astype("f"),
        "cell": cell.astype("f"),
        "volt": volt.astype("f"),
        "gids": np.asarray(res.spike_gids[0], "i2"),
        "times": np.asarray(res.spike_times[0]),
        "events": expected,
        "p": np.asarray(p),
        "n": n,
        "variant": variant,
        "seconds": elapsed,
    }


if __name__ == "__main__":
    from design import settings

    for i, p in enumerate(np.loadtxt("phase4/test.csv", delimiter=",")[:2]):
        for n in (20, 40, 25, 30, 32, 16):
            a = solve(p, n)
            if n in (20, 40, 16):
                tag = {20: "low", 40: "fine", 16: "fast"}[n]
                np.testing.assert_array_equal(
                    a["y"], np.load(f"phase4/data/{tag}_{i}.npz")["y"]
                )
            print(i, n, a["volt"].shape, round(a["seconds"], 3), flush=True)
        for v in ("swap", "nmda", "gabab"):
            z = solve(p, 20, v)
            assert not np.array_equal(z["y"], np.load(f"phase4/data/low_{i}.npz")["y"])
    p = settings("fit")[0].copy()
    p[5] = 1
    solve(p, 20)
    print("QA passed")
