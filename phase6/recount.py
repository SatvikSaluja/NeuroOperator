"""No evaluator imports or new predictions."""

from pathlib import Path
import numpy as np

root = Path(__file__).parent / "long-v2"
y = np.stack([np.load(root / f"data/ring-{i:04}.npz")["y"] for i in range(256)])
for seed in (11, 29, 67):
    a = np.load(root / f"models/forecast-9216-{seed}.npz")["pred"]
    assert a.shape == y.shape
    print(seed, np.linalg.norm(a - y, axis=-1).mean() / np.sqrt(y.shape[-1]))
