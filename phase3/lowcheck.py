import numpy as np
import torch
from assess import effects, out, table
from design import base, traces
from fit import perturb, seeds
from multifidelity import Correction
from sensitivity import compare, secant


@torch.no_grad()
def main():
    y, z = traces("new"), traces("swap")
    a, b = traces("lownew"), traces("lowswap")
    scale = np.load(out / "multifidelity.npz")["scale"]
    raw = {"coarse": (a, b)}
    rows = []
    true = secant(perturb("new", 0, 24), 0.04)
    low = perturb("lownew", 0, 24)
    rows += compare("coarse", "fd.04", secant(low, 0.04), true)
    for mode in ["direct", "residual"]:
        nets = []
        for seed in seeds:
            net = Correction()
            net.load_state_dict(
                torch.load(base / f"ck/mf{mode}{seed}.pt", weights_only=True)["state"]
            )
            nets.append(net.eval())

        def correct(v, nets=nets, mode=mode):
            x = torch.tensor(v / scale, dtype=torch.float32)
            return (
                sum(net(x) for net in nets) / 3 + (x if mode == "residual" else 0)
            ).numpy() * scale

        raw[mode] = (correct(a), correct(b))
        q = correct(low.reshape(-1, 2, 80)).reshape(low.shape)
        rows += compare(mode, "fd.04", secant(q, 0.04), true)
    table("low_effects.csv", effects((y, z), raw))
    table("low_sensitivity.csv", rows)
    np.savez_compressed(out / "low_pairs.npz", **raw)


if __name__ == "__main__":
    main()
