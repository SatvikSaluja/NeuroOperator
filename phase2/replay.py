import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from acquire import run

if __name__ == "__main__":
    items = json.loads(Path("phase2/replay.json").read_text())
    with mp.get_context("spawn").Pool(3) as pool:
        pool.map(run, items)
    for key in ["A", "B"]:
        err = []
        for i in range(32):
            z = np.load(f"phase2/sim/replay{key}_{i}.npz")["y"][:, :320:4].sum(0)
            y = np.load(f"data/off0_{i}.npz")["y"][:, :320:4].sum(0)
            err.append(np.linalg.norm(z - y) / np.linalg.norm(y))
        print(key, "continuous HNN relative error", np.mean(err))
