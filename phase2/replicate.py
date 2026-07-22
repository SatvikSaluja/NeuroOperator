import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from acquire import rows, run
from intervene import intervene

if __name__ == "__main__":
    fresh = [
        (
            "fresh",
            i,
            [
                0.6 + 0.8 * a,
                0.6 + 0.8 * b,
                22 + 8 * t,
                47 + 10 * d,
                500000000 + i * 4096,
                0,
            ],
            500000000 + i * 4096,
        )
        for i, (a, b, t, d) in enumerate(
            np.random.default_rng(20261214).random((64, 4))
        )
    ]
    radius = [
        ("radius", i, p, 2026 + i) for key, i, p, s in rows("hold") if key == "test"
    ]
    Path("phase2/replicate.json").write_text(json.dumps(fresh + radius))
    with mp.get_context("spawn").Pool(4) as pool:
        pool.map(run, fresh)
        pool.map(intervene, radius)
