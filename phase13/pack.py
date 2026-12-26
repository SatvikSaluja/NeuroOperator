"""Export synthetic arrays and frozen GRU weights only from the historical local cache."""

from bench import *
import train as tr
import csv

bundle = {}
for t in range(3):
    for key, v in zip("xpy", data(t, 128)):
        bundle[key + str(t)] = v
for key in "xpy":
    bundle[key + "3"] = np.stack(
        [np.load(f"phase10/cache/grid/3-{i}.npz")[key] for i in range(33000, 33024)]
    )
for s in (11, 29, 67):
    ck = tr.torch.load(f"phase11/cache/w60-{s}-512-30000.pt", weights_only=False)
    assert ck[0] == 30000
    for k, v in ck[1].items():
        bundle[f"{s}_{k}"] = v.numpy()
    bundle[f"{s}_seconds"] = ck[3]
    bundle[f"{s}_pred"] = np.load(f"phase12/cache/pred-30000-{s}.npy")
np.savez_compressed(P / "synthetic.npz", **bundle)
