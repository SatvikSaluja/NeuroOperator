import csv

import numpy as np
import torch
from design import base
from events import events
from torch import nn
from torch.nn import functional as F


def build():
    with open(base / "nodes.csv") as f:
        nodes = list(csv.DictReader(f))
    with open(base / "edges.csv") as f:
        edges = list(csv.DictReader(f))
    pops = ["L2_basket", "L2_pyramidal", "L5_basket", "L5_pyramidal"]
    typeid = np.array([pops.index(v["pop"]) for v in nodes])
    group = np.eye(4)[typeid].T
    pos = np.array([[float(v[k]) for k in "xyz"] for v in nodes])
    fixed = np.c_[
        group.T, pos[:, :2] - 1, pos[:, 2] / 1000, ((pos[:, :2] - 1) ** 2).sum(1) / 2
    ]
    a = np.zeros((3, 4, 24, 24))
    drive = np.zeros((24, 3, 3))
    drive[:, :, 0] = 68
    for item in edges:
        u, v = int(item["source"]), int(item["target"])
        d, w = float(item["realized_delay"]), float(item["realized_weight"])
        r = ["ampa", "nmda", "gabaa", "gabab"].index(item["receptor"])
        if int(item["is_drive"]):
            k = 0 if u < 48 else 1 + r
            drive[v, k, 0] = u - 24
            drive[v, k, 1] = d
            drive[v, k, 2] += w
        else:
            assert 1 <= d < 3
            for j in range(3):
                a[j, r, v, u] += w * max(0, 1 - abs(d - j - 1))
    assert not a[:, :, :12, 12:].any()
    # Keep relative weights and section multiplicity within each receptor.
    a /= a.sum((0, 3)).max(1)[None, :, None, None]
    drive[:, :, 2] /= drive[:, :, 2].max(0)
    return [
        torch.tensor(t, dtype=torch.float32)
        for t in (fixed, group / group.sum(1)[:, None], a, drive)
    ]


FIX, GROUP, ADJ, DRIVE = build()


def make_inputs(p, e=None, pooled=False):
    if e is None:
        e = np.stack([events(v) for v in p])
    e = torch.tensor(e, dtype=torch.float32)
    idx = DRIVE[:, :, 0].long()
    delay = DRIVE[:, :, 1] if not pooled else torch.full_like(DRIVE[:, :, 1], 0.1)
    w = DRIVE[:, :, 2] if not pooled else (DRIVE[:, :, 2] > 0).float()

    def pulse(offset):
        delta = torch.arange(80) - (e[:, idx + offset] + delay)[..., None]
        # Normalized causal Exp2-like pulse, external arrival only.
        t = delta.clamp_min(0)
        decay = torch.tensor([2.0, 2.0, 12.0])[:, None]
        return ((-t / decay).exp() - (-t / 0.30).exp()) * w[None, :, :, None]

    z = pulse(0)
    if np.any(p[:, 5]):
        t = (torch.arange(80) - e[:, 45:69, None] - delay[:, 0, None]).clamp_min(0)
        z[:, :, 0] += ((-t / 2).exp() - (-t / 0.30).exp()) * w[:, 0, None]
    return z


class Causal(nn.Conv1d):
    def forward(self, x):
        return super().forward(
            F.pad(x, (self.dilation[0] * (self.kernel_size[0] - 1), 0))
        )


class GraphNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("fixed", FIX.clone())
        self.register_buffer("group", GROUP.clone())
        adj = ADJ.clone()
        if kind == "shuffled":
            rng = np.random.default_rng(87)
            perm = np.concatenate(
                [rng.permutation(torch.where(row > 0)[0].numpy()) for row in GROUP]
            )
            adj = adj[:, :, :, perm]
        self.register_buffer("adj", adj)
        self.spatial = nn.Linear(8, 8)
        self.input = nn.Linear(6, 8)
        self.source = nn.Linear(8, 1, bias=False)
        self.message = nn.Linear(4, 8, bias=False)
        self.reduce = nn.Linear(8, 4)
        # Shared readout with layer-specific reachability mask.
        self.lift = nn.Conv1d(20, 32, 1)
        self.blocks = nn.ModuleList(
            [Causal(32, 32, 5, dilation=d) for d in (1, 2, 4, 2, 1)]
        )
        self.head = nn.Conv1d(32, 1, 1)

    def transport(self, s, b):
        # s is B x neuron x time, adj is lag x receptor x target x source.
        if self.kind == "node":
            return s[:, :, None].expand(-1, -1, 4, -1)
        if self.kind == "instant":
            z = (self.adj.sum(0).reshape(96, 24) @ s).view(-1, 4, 24, 80)
        else:
            z = (self.adj.reshape(-1, 24) @ s).view(-1, 3, 4, 24, 80)
            z = sum(F.pad(z[:, i, :, :, : 79 - i], (i + 1, 0)) for i in range(3))
        # Only L5 basket -> L5 pyramidal GABA-A uses the second gain.
        inhib = (
            self.adj[:, 2]
            * self.group[2].gt(0)[None, None, :]
            * self.group[3].gt(0)[None, :, None]
        )
        if self.kind == "instant":
            delta = inhib.sum(0) @ s
        else:
            parts = (inhib.reshape(-1, 24) @ s).view(-1, 3, 24, 80)
            delta = sum(F.pad(parts[:, i, :, : 79 - i], (i + 1, 0)) for i in range(3))
        adjustment = (b - 1)[:, None, None] * delta
        return torch.stack([z[:, 0], z[:, 1], z[:, 2] + adjustment, z[:, 3]], 2)

    def forward(self, x, gains):
        a, b = gains.unbind(-1)
        if self.kind == "pool":
            # Remove identity before any learning. Population means only.
            x = torch.einsum(
                "np,bpct->bnct",
                self.fixed[:, :4],
                torch.einsum("pn,bnct->bpct", self.group, x),
            )
        z = (
            x
            * torch.stack([a, torch.ones_like(a), torch.ones_like(a)], 1)[
                :, None, :, None
            ]
        )
        hist = torch.cat([z, F.pad(z[:, :, :, :-2], (2, 0))], 2).transpose(-1, -2)
        hidden = F.gelu(self.input(hist) + self.spatial(self.fixed)[None, :, None, :])
        if self.kind == "weighted":
            src = z.sum(2)
        else:
            src = self.source(hidden).squeeze(-1)
        msg = self.transport(src, b)
        h = self.reduce(F.gelu(hidden + self.message(msg.transpose(-1, -2))))
        pooled = (
            (self.group @ h.flatten(2))
            .reshape(len(x), 4, 80, 4)
            .transpose(2, 3)
            .flatten(1, 2)
        )
        both = pooled[:, None].expand(-1, 2, -1, -1)
        mask = torch.ones(2, 16)
        mask[0, 8:] = 0
        a0 = (a - 1) / 0.4
        b0 = (b - 1) / 0.4
        cond = torch.stack(
            [
                torch.stack([a0, b0 * 0, a * 0, a * 0 + 1], 1),
                torch.stack([a0, b0, a * 0 + 1, a * 0], 1),
            ],
            1,
        )
        t = torch.cat(
            [both * mask[None, :, :, None], cond[..., None].expand(-1, -1, -1, 80)], 2
        )
        v = self.lift(t.reshape(-1, 20, 80))
        for block in self.blocks:
            v = v + F.gelu(block(v))
        return self.head(v).reshape(-1, 2, 80)
