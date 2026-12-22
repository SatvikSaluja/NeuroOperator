import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).parent / "grid-v1"
data = root / "data"
data.mkdir(exist_ok=True)
params = np.random.default_rng(831709).uniform(size=(184, 4)) * [0.8, 0.8, 8, 10] + [
    0.6,
    0.6,
    22,
    47,
]
params = np.c_[params, 1770000000 + 4096 * np.arange(184), np.zeros(184)]


def file(i, n, which):
    return data / f"{which}-{i}-{n}.npz"


def make(i, n, which, variant="base"):
    f = file(i, n, which if variant == "base" else which + "-" + variant)
    if f.exists() and variant == "base":
        with np.load(f) as z:
            np.testing.assert_array_equal(z["p"], params[i])
        return
    p = params[i].copy()
    if variant in ("Eplus", "Eminus", "Iplus", "Iminus"):
        p[int(variant.startswith("I"))] += 0.04 if variant.endswith("plus") else -0.04
    if f.exists():
        with np.load(f) as z:
            np.testing.assert_array_equal(z["p"], p)
        return
    drive = "swap" if variant == "swap" else "base"
    if which == "ref":
        from circuit import h, network
        from solver_inputs import external

        t = time.perf_counter()
        net = network(*p)
        from unittest.mock import patch

        orig = type(net)._instantiate_drives

        def assign(obj, tstop, n_trials):
            orig(obj, tstop, n_trials)
            events = external(p, drive)
            for key, a, b in [("prox0", 0, 24), ("dist", 24, 45)]:
                obj.external_drives[key]["events"][0][:] = [
                    [float(x)] for x in events[a:b]
                ]

        from contextlib import nullcontext

        with (
            patch.object(type(net), "_instantiate_drives", assign)
            if drive == "swap"
            else nullcontext()
        ):
            d = h.simulate_dipole(net, tstop=80, dt=1 / n, n_trials=1, verbose=False)[0]
        y = np.stack([d.data[k][::n][:80] for k in ["L2", "L5"]])
        r = dict(y=y, seconds=time.perf_counter() - t)
        np.testing.assert_allclose(d.times[::n], np.arange(81), atol=1e-7, rtol=0)
        np.testing.assert_allclose(d.data["agg"][::n][:80], y.sum(0), atol=1e-12)
        g = np.array(net.cell_response.spike_gids[0], int)
        np.testing.assert_array_equal(
            np.asarray(net.cell_response.spike_times[0])[g >= 24],
            external(p, drive)[g[g >= 24] - 24],
        )
        r["spikes"] = sum(g < 24)
    else:
        import json

        from adaptive import integrate

        opt = dict(
            json.loads(Path("phase5/locked/layer_coefficients.json").read_text())["F20"]
        )
        opt["closure"] = np.array(opt["closure"]) * (40 / n)
        r = {}
        for k, o in [("q", dict(maximum=2, fixed=True, baskets=False)), ("f", opt)]:
            t = time.perf_counter()
            a = integrate(p, lib="swift", ticks=n, v=drive, **o)
            r[k] = a["y"]
            r[k + "_s"] = time.perf_counter() - t
            r[k + "_count"] = sum(a["gids"] < 24)
    assert all(np.isfinite(v).all() for v in r.values())
    with f.with_suffix(".tmp").open("wb") as w:
        np.savez_compressed(w, p=p, **r)
    f.with_suffix(".tmp").replace(f)


if __name__ == "__main__":
    which = sys.argv[1]
    if len(sys.argv) == 2:
        for n in [40, 160, 320]:
            make(0, n, which)
            with np.load(file(0, n, which)) as z:
                print(n, [(k, z[k].item()) for k in z if z[k].ndim == 0], flush=True)
    else:
        for i in range(int(sys.argv[2]), 184, int(sys.argv[3])):
            if (root.parent / "STOP").exists():
                raise SystemExit(1)
            for n in [40, 160] if i < 120 else [40, 80, 160, 320]:
                make(i, n, which)
            if i % 10 < 3:
                print(i, flush=True)
