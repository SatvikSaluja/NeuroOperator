import numpy as np
from pathlib import Path

out = Path("phase15/cache/input")
out.mkdir(parents=True, exist_ok=True)
for d in (10, 20, 30):
    for i in range(48):
        z = dict(
            default=np.full(d, 0.5),
            truth=np.random.default_rng((143000 if i < 32 else 151000) + i).random(d),
        )
        if i < 32:
            for arm in ("hybrid", "cma", "abc"):
                with np.load(f"phase14/cache/fit/jobs/1-{d}-{i}-{arm}.npz") as r:
                    np.testing.assert_array_equal(z["truth"], r["truth"])
                    z[arm] = r["3600_estimate"]
                    z["y"] = r["y"]
        np.savez(out / f"{d}-{i}.npz", **z)
