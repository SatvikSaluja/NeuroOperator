"""Matched dense-output, gated-voltage and temporal transport objectives.

Fine voltages supervise the auxiliary head only at training. At inference
every input is a feature of the numerical control and the known gains.
"""

import copy
import time
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from common import LOG, MODELS, lock, path, log, atomic
from cells import Cells
from learn import loss_fn
from cell_search import Sum
from refine import collect
from search import measure, guard


class DenseCells(Cells):
    def __init__(self, arm):
        super().__init__(20, width=16, depth=3, mode="full", spectral=True)
        self.arm = arm
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(16, 15, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def all_samples(self, x, g):
        h = self.encode(x, g)
        q = self.out(h).view(len(x), 2, 9, 15, 80)
        delta = q[:, :, :, :5] * self.local_scale.unsqueeze(-1)
        d = x[:, :, :, :5]
        if self.arm.startswith("transport"):
            # First-order local translation from a central difference of the paid solve.
            # The time adjustment in ms is bounded by the 0.2 ms sample interval.
            a = d.transpose(-2, -1).reshape(len(x), 2, 9, 400)
            grad = torch.diff(torch.cat([a[..., :1], a, a[..., -1:]], -1), dim=-1)
            grad = (grad[..., :-1] + grad[..., 1:]) * 0.5
            grad = grad.view(len(x), 2, 9, 80, 5).transpose(-2, -1)
            delta = delta + 0.5 * torch.tanh(q[:, :, :, 10:]) * grad
        v = x[:, :, :, 5:10] + 10 * q[:, :, :, 5:10]
        return d + delta, v

    def forward(self, x, g):
        return self.all_samples(x, g)[0][:, :, :, 0]

    def objective(self, x, g, y, t):
        q, u = self.all_samples(x, g)

        def score(a, b):
            l = loss_fn(self, a.sum(2), b.sum(2), "relative")
            r = (a - b) / (self.local_scale / 0.15)
            return l + r.square().mean()

        primary = score(q[:, :, :, 0], y[:, :, :, 0])
        if self.arm == "one":
            return primary
        dense = score(q.flatten(3), y.flatten(3))
        loss = 0.5 * (primary + dense)
        if self.arm.endswith("gated"):
            # The actual threshold in this circuit is zero mV. A bounded sigmoid
            # and a voltage term penalize local crossing and amplitude errors.
            gates = lambda a: torch.sigmoid(a / 4.0)
            loss = (
                loss
                + 0.12 * (gates(u) - gates(t)).square().mean()
                + 0.05 * ((u - t) / 80).square().mean()
            )
        return loss


@lru_cache(maxsize=1)
def library(count):
    x, g, r = collect(20, "deliver3", "train", count, "cell")
    y = []
    v = []
    for i in range(count):
        with np.load(path("train", i, 40)) as f:
            y.append(f["cell"])
            v.append(f["volt"].reshape(2, 12, -1)[:, 3:])
    shape = lambda a: (
        torch.from_numpy(np.stack(a)).reshape(count, 2, 9, 80, 5).transpose(3, 4)
    )
    y = shape(y)
    v = shape(v)
    assert torch.equal(y[:, :, :, 0], r)
    u, h, c = collect(20, "deliver3", "val", 128, "cell")
    return (x, g, y, v), (u, h, c.sum(2))


def fit(arm, seed, count, steps, stop):
    label = f"multitask-{arm}-{count}-{steps}-{seed}"
    p = MODELS / (label + ".pt")
    cfg = dict(
        arm=arm, count=count, seed=seed, steps=steps, model="DenseCells", name=label
    )
    state = torch.load(p, weights_only=True) if p.exists() else None
    if state:
        assert cfg == state["cfg"]
        if state["step"] == steps:
            return state["best"]["rel"]
    data, val = library(count)
    torch.manual_seed(seed)
    m = DenseCells(arm)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    hist = []
    elapsed = 0.0
    begin = 0
    best = None
    if state:
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sch.load_state_dict(state["sch"])
        hist = state["history"]
        elapsed = state["seconds"]
        begin = state["step"]
        best = state["best"]
        torch.set_rng_state(state["rng"])
    else:
        m.normalize(data[0], data[2][:, :, :, 0])
        m.local_scale.mul_(0.15)
    start = time.monotonic()
    for step in range(begin + 1, steps + 1):
        m.train()
        idx = torch.randint(count, (8,))
        opt.zero_grad(set_to_none=True)
        loss = m.objective(*[a[idx] for a in data])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 80 == 0:
            stats = measure(Sum(m), val)
            hist.append(dict(step=step, loss=loss.item(), **stats))
            if best is None or stats["rel"] < best["rel"]:
                best = dict(step=step, weights=copy.deepcopy(m.state_dict()), **stats)
            result = dict(
                cfg=cfg,
                step=step,
                best=best,
                history=hist,
                model=m.state_dict(),
                opt=opt.state_dict(),
                sch=sch.state_dict(),
                rng=torch.get_rng_state(),
                seconds=elapsed + time.monotonic() - start,
            )
            torch.save(result, p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
            atomic(
                LOG / "multitask.json", dict(label=label, step=step, rel=best["rel"])
            )
            guard(stop)
    log(
        "multitask",
        label=label,
        seconds=result["seconds"],
        rel=best["rel"],
        beststep=best["step"],
    )
    print(
        label,
        best["step"],
        round(best["rel"], 7),
        round(result["seconds"], 2),
        flush=True,
    )
    return best["rel"]


def main():
    arms = ["one", "dense", "gated", "transport", "transport-gated"]
    stop = time.monotonic() + 3000
    results = {a: fit(a, 11, 2048, 2400, stop) for a in arms}
    # Carry the best distinct objective and the single-output control forward.
    top = min(arms[1:], key=results.get)
    atomic(LOG / "multitask_pilot.json", dict(results=results, best=top))
    for seed in [29, 67]:
        for arm in [top, "one"]:
            fit(arm, seed, 2048, 2400, stop)
    if results[top] < results["one"] * 0.97:
        fit(top, 11, 4096, 7200, stop)


if __name__ == "__main__":
    with lock("multitask"):
        main()
