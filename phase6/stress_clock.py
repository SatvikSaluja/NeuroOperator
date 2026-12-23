"""Serial single-thread CPU benchmark, excludes construction/deserialization and disk."""

import csv
from time import perf_counter

from base import guard, np, path, run, sys


def benchmark(method):
    if method == "sim":
        import sim

        cells = [sim.Cell(j) for j in range(16)]
        options = [10, 20, 40, 80]
    else:
        from stress_model import get, pack, rollout, torch

        torch.set_grad_enabled(False)
        options = ["frozen", "direct"]
        nets = {k: get(k, 11) for k in options}
    rows = []
    for k in options:
        for gain in ["1.0", "4.0"]:
            for i in [-1, *range(12)]:
                guard()
                with np.load(path("test16", max(0, i))) as d:
                    x, p, m = d["x"], d["p"], d[gain + "_m"]
                    ref = d[gain]
                t = perf_counter()
                if method == "sim":
                    sim.h.dt = 1 / k
                    sim.steps = k // 2
                    y = sim.solve(cells, x, p, True, edges=m)[0]
                else:
                    z = pack(x[None], p[None], torch.float64)
                    if k == "direct":
                        y = (nets[k](z, torch.as_tensor(m[None])) * 30 - 65).numpy()[0]
                    else:
                        y = rollout(nets[k], z, p[None], m[None])[0]
                dt = perf_counter() - t
                if i < 0:
                    continue
                if method == "sim" and k == 40:
                    np.testing.assert_array_equal(y, ref)
                if method == "ml":
                    with np.load(run / f"models/test-16-{gain}-{k}-11.npz") as pred:
                        np.testing.assert_allclose(y, pred["a"][i], atol=1e-6, rtol=0)
                rows.append([k, gain, i, dt])
                np.save(run / f"data/clock-{k}-{gain}-{i}.npy", y)
    with (run / f"clock-{method}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "gain", "case", "seconds"])
        w.writerows(rows)


if __name__ == "__main__":
    benchmark(sys.argv[2])
