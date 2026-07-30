import sys
import time

import numpy as np
from design import base, settings

if __name__ == "__main__" and "hnn" in sys.argv:
    from generate import h, network

    for dt in (0.025, 0.05):
        vals = []
        for p in settings("new")[:9]:
            t = time.perf_counter()
            net = network(*p)
            d = h.simulate_dipole(net, tstop=80.0, dt=dt, n_trials=1, verbose=False)[0]
            _y = np.stack([d.data[k][:: round(1 / dt)][:80] for k in ["L2", "L5"]])
            vals.append(time.perf_counter() - t)
        print(
            "solver",
            dt,
            "median ms",
            1000 * np.median(vals[1:]),
            "IQR",
            1000 * np.percentile(vals[1:], [25, 75]),
        )
elif __name__ == "__main__":
    import torch
    from assess import ensemble, out, patterns
    from fit import batch
    from graph import ADJ, GraphNet
    from multifidelity import Correction

    p = settings("new")
    e = patterns("new")
    with torch.no_grad():
        model = ensemble("graph")
        for n in (1, 16):
            g = torch.tensor(p[:n, :2]).float()
            for known in [True, False]:
                s = []
                for i in range(25 if known else 10):
                    start = time.perf_counter()
                    v = model(batch(p[:n], e[:n] if known else None), g).sum(1)
                    s.append((time.perf_counter() - start) * 1000 / n)
                print("graph batch, timestamps, ms", n, known, np.median(s[2:]))
        scale = np.load(out / "multifidelity.npz")["scale"]
        x = np.load(out / "multifidelity.npz")["coarse"][:1]
        nets = []
        for seed in [11, 29, 67]:
            net = Correction()
            net.load_state_dict(
                torch.load(base / f"ck/mfresidual{seed}.pt", weights_only=True)["state"]
            )
            nets.append(net.eval())
        ts = []
        for _ in range(100):
            start = time.perf_counter()
            z = torch.tensor(x / scale, dtype=torch.float32)
            result = (sum(m(z) for m in nets) / 3 + z).numpy() * scale
            ts.append(time.perf_counter() - start)
        print("residual overhead ms", np.median(ts[10:]) * 1000)
        data = [
            torch.load(f, weights_only=True) for f in sorted((base / "ck").glob("*.pt"))
        ]
        print(
            "fits",
            len(data),
            "seconds",
            sum(x.get("info", x)["seconds"] for x in data),
            "KiB",
            max(x.get("info", x).get("rss", 0) for x in data),
        )
        vals = []
        for path in (base / "data").glob("*.npz"):
            with np.load(path) as f:
                vals.append((float(f["seconds"]), int(f["rss"])))
        print("simulations", len(vals), np.sum(vals, 0)[0], np.max(vals, 0)[1])
        print(
            "shuffled relative operator change",
            float((GraphNet("shuffled").adj - ADJ).norm() / ADJ.norm()),
        )
