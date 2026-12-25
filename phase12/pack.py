"""Build synthetic replay inputs from the local research cache only."""

import sys

sys.path.insert(0, "phase11")
import train as t
from stats12 import *

k = "w60-11-512-7200"
x, y = t.samples(512)
vx, b, _ = t.data(42000, 64, 3)
w = t.torch.load(t.C / (k + ".pt"), weights_only=False)[1]
np.savez_compressed(
    P / "fit_inputs.npz",
    x=x.numpy(),
    y=y.numpy(),
    vx=vx.numpy(),
    b=b[:, 7::8].numpy(),
    **{k: v.numpy() for k, v in w.items()},
)
y = np.vstack(
    [np.load(C / f"{t}-{i}.npz")["y"] for t in range(3) for i in range(870001, 870129)]
)
np.savez_compressed(
    P / "predictions.npz",
    y=y,
    **{f.stem: np.load(f) for f in sorted(C.glob("pred-*.npy"))},
)
