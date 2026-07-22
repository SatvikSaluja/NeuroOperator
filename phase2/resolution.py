import numpy as np
import torch
from eval2 import configs, seeds
from study import encode, out, read, restore, root
from torch import nn

from evaluate import ci, metrics, upsample


@torch.no_grad()
def main():
    p, y = read("test")
    members = [restore(configs["H"], s) for s in seeds]
    x = encode(p, "pop", 160)

    def call():
        return np.mean([net(x).numpy() * sd for net, sd in members], 0)

    plain = call()
    for net, _ in members:
        for block in net.blocks:
            if isinstance(block, nn.Conv1d):
                block.dilation = (block.dilation[0] * 2,)
                block.padding = (block.padding[0] * 2,)
    scaled = call()
    coarse = np.load(out / "predictions.npz")["H_test"].mean(0)
    interp = upsample(torch.tensor(coarse)).numpy()
    for label, z in [("native", plain), ("preserve_ms", scaled), ("linear", interp)]:
        r = metrics(z, y)
        print(
            label, r["rel"].mean(), ci(r["rel"]), r["latency"].mean(), r["power"].mean()
        )
    print(
        "paired scaled vs interpolated",
        ci(metrics(scaled, y)["rel"] - metrics(interp, y)["rel"]),
    )
    files = list((root / "sim").glob("*.npz"))
    print(
        "total samples, time",
        len(files),
        sum(float(np.load(f)["seconds"]) for f in files),
    )
    z = np.load(out / "predictions.npz")
    y = z["truth_test"].sum(1)
    print("median peak", np.median(abs(y).max(1)))
    for k in ["B", "C", "H"]:
        m = z[k + "_test"].mean(0).sum(1)
        diff = abs(abs(y).argmax(1) - abs(m).argmax(1))
        print(
            k,
            "median, >10, switches",
            np.median(diff),
            (diff > 10).mean(),
            np.mean((abs(y).argmax(1) < 45) != (abs(m).argmax(1) < 45)),
        )


if __name__ == "__main__":
    main()
