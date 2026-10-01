"""Paired gain supervision vs the same trajectories, minibatches and updates.

The observations are 0.08 apart in the chosen gain. A contrast tests the
whole coarse-to-corrected computation, including changes in event thresholds.
The explicit condition path alone is not its derivative.
"""

import copy
import time
from functools import lru_cache
import torch
from common import MODELS, LOG, atomic, lock, log
from cell_search import construct, Sum
from refine import collect
from search import measure, guard


def read(n):
    return torch.load(MODELS / (n + ".pt"), weights_only=True)


def net(item):
    m = construct(item["cfg"])
    m.load_state_dict(item["best"]["weights"])
    return m.eval()


def contrasts(x):
    # B,4,2,80 -> B,2,2,80
    return x[:, ::2] - x[:, 1::2]


def packaged(s, n):
    batches = [
        collect(20, "deliver3", s, n, "cell", v) for v in ["a+", "a-", "b+", "b-"]
    ]
    return tuple(torch.stack(items, 1) for items in zip(*batches))


@lru_cache(maxsize=1)
def library():
    base, val = [
        collect(20, "deliver3", s, n, "cell")
        for s, n in [("train", 2048), ("val", 128)]
    ]
    train = packaged("train", 128)
    evaluation = packaged("val", 32)
    return base, val, train, evaluation


def relJ(y, r):
    J = contrasts(y).sum(2)
    R = contrasts(r).sum(2)
    return ((J - R).square().sum((0, -1)) / R.square().sum((0, -1))).sqrt()


@torch.no_grad()
def score(m, val, pair):
    v, d, u = val
    out = measure(Sum(m), (v, d, u.sum(2)))
    a, b, c = pair
    m.eval()
    q = m(a.flatten(0, 1), b.flatten(0, 1)).sum(2).reshape(len(c), 4, 2, 80)
    exc, inh = relJ(q, c.sum(3)).tolist()
    out.update(excitatory=exc, inhibitory=inh)
    return out


def train(seed, strength, deadline, steps=1200):
    base, val, pair, test = library()
    name = f"contrast-{seed}-{strength}"
    p = MODELS / (name + ".pt")
    if p.exists():
        r = read(name)
        if r["step"] == steps:
            return
    parent = f"refined-20-2048-3200-{seed}"
    r = read(parent)
    cfg = dict(r["cfg"], name=name, parent=parent, contrast=strength, steps=steps)
    m = net(r)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    generator = torch.Generator().manual_seed(550 + seed)
    best = None
    hist = []
    begin = 0
    sec = 0.0
    if p.exists():
        r = read(name)
        assert r["cfg"] == cfg
        m.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        sch.load_state_dict(r["sch"])
        generator.set_state(r["generator"])
        hist = r["history"]
        best = r["best"]
        begin = r["step"]
        sec = r["seconds"]
    else:
        hist.append(dict(step=0, **score(m, val, test)))
    before = time.monotonic()
    x, g, y = base
    a, b, c = pair
    diff = contrasts(c.sum(3))
    # Energize both gain contrasts equally, using training scales only.
    scale = diff.sum(2).square().mean((0, -1)).sqrt().clamp_min(1e-10)
    for step in range(begin + 1, steps + 1):
        m.train()
        j = torch.randint(len(y), (4,), generator=generator)
        k = torch.randint(len(c), (2,), generator=generator)
        t = torch.randint(2, (2,), generator=generator)
        r = (2 * t[:, None] + torch.arange(2)).reshape(-1)
        ids = k.repeat_interleave(2)
        bx, bg, by = [torch.cat([aa[j], bb[ids, r]]) for aa, bb in zip(base, pair)]
        q = m(bx, bg)
        from learn import loss_fn

        e = q - by
        ordinary = (
            loss_fn(m, q.sum(2), by.sum(2), "relative")
            + 0.15**2 * (e / m.local_scale).square().mean()
        )
        delta = e[4:].sum((1, 2))
        dd = ((delta[::2] - delta[1::2]) / scale[t, None]).square().mean()
        loss = ordinary + strength * dd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 80 == 0:
            metrics = score(m, val, test)
            hist.append(dict(step=step, loss=loss.item(), **metrics))
            # Select both arms by waveform alone, independent of response metrics.
            if best is None or metrics["rel"] < best["rel"]:
                best = dict(weights=copy.deepcopy(m.state_dict()), **hist[-1])
            record = dict(
                cfg=cfg,
                best=best,
                history=hist,
                step=step,
                model=m.state_dict(),
                opt=opt.state_dict(),
                sch=sch.state_dict(),
                generator=generator.get_state(),
                seconds=sec + time.monotonic() - before,
                scales=scale,
            )
            torch.save(record, p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
            atomic(LOG / "contrast_status.json", dict(name=name, **hist[-1]))
            guard(deadline)
    summary = {k: v for k, v in best.items() if k != "weights"}
    log("sensitivity_training", label=name, seconds=record["seconds"], **summary)
    print(
        name,
        " ".join(
            f"{k}={v:.5g}"
            for k, v in summary.items()
            if k in ["step", "rel", "excitatory", "inhibitory"]
        ),
        flush=True,
    )


if __name__ == "__main__":
    with lock("contrast"):
        stop = time.monotonic() + 1400
        for seed in [11, 29, 67]:
            for strength in [0, 0.05]:
                train(seed, strength, stop)
