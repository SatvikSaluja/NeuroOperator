"""Post-hoc bottleneck probes. No model selection or change to the primary estimand."""

from unittest.mock import patch

import fit
import numpy as np
import torch
from analysis4 import change, metrics, read, root, save, test
from design import settings, traces
from graph import GROUP
from probe import Transport, inputs


def main():
    x = inputs(settings("fit"), True)
    y = torch.tensor(traces("fit")).float()
    g = torch.tensor(settings("fit")[:, :2]).float()
    idx = torch.randperm(1024, generator=torch.Generator().manual_seed(919))[
        :256
    ].repeat(4)
    scale = y[idx].square().mean((0, 2), keepdim=True).sqrt()
    val = settings("val")
    data = (
        x[idx],
        g[idx],
        y[idx] / scale,
        inputs(val, True),
        torch.tensor(val[:, :2]).float(),
        torch.tensor(traces("val")).float(),
        scale,
    )
    with patch.object(fit, "base", root), patch.object(fit, "GraphNet", Transport):
        for seed in [11, 29]:
            fit.train("subset", seed, data, 400)
    audit(x, y, g, idx)


@torch.no_grad()
def audit(x, y, g, idx):
    e = np.concatenate([read(k, 32, "e") for k in ["fine", "fineswap"]])
    t = inputs(np.tile(test, (2, 1)), True, e)
    theta = torch.tensor(test[:, :2]).float().repeat(2, 1)
    proj = (GROUP.T > 0).float() @ GROUP
    rows = []
    for name in ["subset", "original", "graph"]:
        qq = []
        for seed in [11, 29]:
            if name == "graph":
                m, scale = fit.load(name, seed)
            else:
                ck = torch.load(root / f"ck/{name}{seed}.pt", weights_only=True)
                m = Transport(name)
                m.load_state_dict(ck["state"])
                scale = ck["scale"]
            k = idx[:256] if name == "subset" else torch.arange(1024)
            train = torch.cat([m(x[j], g[j]) * scale for j in k.split(32)])
            u = {}

            def before(_m, args, u=u):
                u["pre"] = args[0]

            def after(_m, args, out, u=u):
                u["post"] = args[0]
                u["reduce"] = out

            m.source.register_forward_pre_hook(before)
            m.reduce.register_forward_hook(after)
            q = (m(t, theta) * scale).numpy()
            row = {
                "name": name,
                "seed": seed,
                "train": metrics(train.numpy(), y[k].numpy())["rel"].mean(),
                "rel": metrics(q[:32], read("fine"))["rel"].mean(),
            }
            for layer, a in u.items():
                d = (a[:32] - a[32:]).flatten(2)
                row[layer] = float((proj @ d).square().sum() / d.square().sum())
                row[layer + "RMS"] = float(d.square().mean().sqrt())
            rows.append(row)
            qq.append(q)
        q = np.mean(qq, 0)
        print(
            name,
            metrics(q[:32], read("fine"))["rel"].mean(),
            change(
                read("fine").sum(1),
                read("fineswap").sum(1),
                q[:32].sum(1),
                q[32:].sum(1),
            ),
        )
    save("diagnostic", rows)


if __name__ == "__main__":
    main()
