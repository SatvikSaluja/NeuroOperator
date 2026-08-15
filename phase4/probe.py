"""Use Phase III initialization and optimizer for four equal-budget transport diagnostics."""

from unittest.mock import patch

import fit
import numpy as np
import torch
from design import settings, traces
from events import events
from graph import DRIVE, GraphNet
from state import root


class Transport(GraphNet):
    def __init__(self, kind):
        super().__init__("graph")
        self.variant = kind
        d = torch.arange(80)[None, :] - torch.arange(80)[:, None]
        self.register_buffer(
            "kernel", torch.where(d >= 0, torch.exp(-d / 5.0) * (1 - np.exp(-0.2)), 0.0)
        )

    def transport(self, s, b):
        z = super().transport(s, b)
        if self.variant in ("trace", "loop"):
            z = z @ self.kernel
        if self.variant == "loop":
            # Second delayed traversal, no new learned weights.
            q = torch.tanh(z[:, :, 0] + z[:, :, 1] - z[:, :, 2] - z[:, :, 3])
            z = z + super().transport(q, b) @ self.kernel
        return z


def inputs(p, old=False, e=None):
    if e is None:
        e = np.stack([events(v) for v in p])
    if old:
        return fit.batch(p, e)
    x = torch.tensor(e, dtype=torch.float32)[:, DRIVE[:, :, 0].long()]
    t = (torch.arange(80) - (x + DRIVE[:, :, 1])[..., None]).clamp_min(0)
    return DRIVE[:, :, 2, None] * (
        (-t / torch.tensor([5.0, 5.0, 20.0])[:, None]).exp()
        - (-t / torch.tensor([0.5, 0.5, 1.0])[:, None]).exp()
    )


if __name__ == "__main__":
    p, v = settings("fit"), settings("val")
    y = torch.tensor(traces("fit")).float()
    scale = y.square().mean((0, 2), keepdim=True).sqrt()
    with patch.object(fit, "base", root), patch.object(fit, "GraphNet", Transport):
        for old, names in [
            (True, ["original"]),
            (False, ["kinetics", "trace", "loop"]),
        ]:
            data = (
                inputs(p, old),
                torch.tensor(p[:, :2]).float(),
                y / scale,
                inputs(v, old),
                torch.tensor(v[:, :2]).float(),
                torch.tensor(traces("val")).float(),
                scale,
            )
            for seed in [11, 29]:
                for name in names:
                    fit.train(name, seed, data, 400)
