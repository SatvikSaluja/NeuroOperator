import numpy as np
import torch
from assess import ensemble, out, patterns, table
from design import settings, traces
from eval2 import configs, seeds
from fit import batch, perturb
from study import encode, restore


def function(name, p, e):
    if name in configs:
        name = configs[name]
        members = [restore(name, s) for s in seeds]
        for net, _ in members:
            net.requires_grad_(False)
        x = encode(p, name.split("-")[1], 80, e)[:, :-2]

        def f(g):
            z = torch.cat((x, ((g - 1) / 0.4)[:, :, None].expand(-1, -1, 80)), 1)
            return (
                sum(m(z) * torch.tensor(scale, dtype=z.dtype) for m, scale in members)
                / 3
            )
    else:
        pred = ensemble(name)
        x = batch(p, e)

        def f(g):
            return pred(x, g)

    return f


def secant(a, h):
    return (a[:, ::2] - a[:, 1::2]) / (2 * h)


def compare(name, method, J, R):
    rows = []
    for i, gain in enumerate(["exc", "inh"]):
        for layer, label in [(None, "sum"), (0, "L2"), (1, "L5")]:
            x, y = [a[:, i].sum(1) if layer is None else a[:, i, layer] for a in [J, R]]
            den = np.linalg.norm(y)
            mag = np.linalg.norm(x)
            rows.append(
                {
                    "name": name,
                    "method": method,
                    "gain": gain,
                    "layer": label,
                    "rms": np.mean(x * x) ** 0.5,
                    "ref_rms": np.mean(y * y) ** 0.5,
                    "rel": np.linalg.norm(x - y) / den if den > 1e-10 else None,
                    "ratio": mag / den if den > 1e-10 else None,
                    "cosine": (x * y).sum() / (mag * den)
                    if mag * den > 1.0e-15
                    else None,
                }
            )
    return rows


def main():
    P = settings("new")[:24]
    e = patterns("new", 24)
    g = torch.tensor(P[:, :2]).float()
    shifts = torch.tensor([[1.0, 0], [-1.0, 0], [0, 1], [0, -1]])
    cross = torch.tensor([[1.0, 1], [1.0, -1], [-1.0, 1], [-1.0, -1]])

    def interaction(y):
        return (y[:, 0] + y[:, 3] - y[:, 1] - y[:, 2]) / (4 * 0.04**2)

    refs = [secant(perturb("new", j, 24), h) for j, h in enumerate([0.04, 0.01])]
    truth = interaction(
        np.stack([traces("cross" + str(i), 16) for i in range(4)], 1)
    ).sum(1)
    rows = compare("HNN", "small_vs_large", refs[1], refs[0])
    raw = {"J04": refs[0], "J01": refs[1], "interaction": truth}
    ir = []
    for name in ["B", "C", "H", "node", "graph", "paired", "secant"]:
        f = function(name, P, e)
        J = np.stack(
            [
                torch.autograd.functional.jvp(f, g, v.expand_as(g))[1].numpy()
                for v in torch.eye(2)
            ],
            1,
        )
        raw[name] = J
        for h, r in zip([0.04, 0.01], refs):
            finite = secant(np.stack([f(g + h * d).numpy() for d in shifts], 1), h)
            raw[name + str(h)] = finite
            rows.extend(compare(name, "ad" + str(h), J, r))
            rows.extend(compare(name, "fd" + str(h), finite, r))
        tiny = secant(np.stack([f(g + 0.001 * d).numpy() for d in shifts], 1), 0.001)
        rows.extend(compare(name, "numerics", tiny, J))
        q = interaction(np.stack([f(g + 0.04 * d).numpy() for d in cross], 1)[:16]).sum(
            1
        )
        ir.append(
            {
                "name": name,
                "ratio": np.linalg.norm(q) / np.linalg.norm(truth),
                "rel": np.linalg.norm(q - truth) / np.linalg.norm(truth),
                "cosine": (q * truth).sum() / np.linalg.norm(q) / np.linalg.norm(truth),
            }
        )
    table("sensitivity.csv", rows)
    table("interaction.csv", ir)
    np.savez_compressed(out / "derivatives.npz", **raw)


if __name__ == "__main__":
    main()
