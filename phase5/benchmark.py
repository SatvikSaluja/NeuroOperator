"""Validate fixed-grid HNN and retain a small numerical diagnostic on historic cases."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from circuit import h, network

base = Path("phase5")


def main():
    rows = []
    par = np.loadtxt("phase4/test.csv", delimiter=",")
    for i, p in enumerate(par[:5]):
        for n in np.roll([40, 32, 30, 25, 20, 16], i):
            t = time.perf_counter()
            net = network(*p)
            dip = h.simulate_dipole(
                net, tstop=80.0, dt=1 / int(n), n_trials=1, verbose=False
            )[0]
            elapsed = time.perf_counter() - t
            y = np.stack([dip.data[k][::n][:80] for k in ("L2", "L5")])
            np.testing.assert_allclose(dip.times[::n][:80], np.arange(80), atol=1e-8)
            assert np.isfinite(y).all()
            if n in [40, 20, 16]:
                tag = {40: "fine", 20: "low", 16: "fast"}[n]
                np.testing.assert_array_equal(
                    y, np.load(f"phase4/data/{tag}_{i}.npz")["y"]
                )
            v = np.load(f"phase4/data/fine_{i}.npz")["y"].sum(0)
            rows.append(
                {
                    "case": i,
                    "n": int(n),
                    "sec": elapsed,
                    "rel": np.linalg.norm(y.sum(0) - v) / np.linalg.norm(v),
                    "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            )
            if i == 0:
                print(
                    n,
                    round(elapsed, 3),
                    len(net.cell_response.spike_times[0]),
                    flush=True,
                )
    (base / "pilot.json").write_text(json.dumps(rows, indent=1))
    for n in [40, 32, 30, 25, 20, 16]:
        q = [r for r in rows if r["case"] and r["n"] == n]
        print(
            n,
            np.round(
                [np.median([r["sec"] for r in q]), np.mean([r["rel"] for r in q])], 5
            ),
        )


if __name__ == "__main__":
    main()
