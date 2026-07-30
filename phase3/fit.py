import copy
import json
import resource
import sys
import time

import numpy as np
import torch
from design import base, settings, traces
from graph import GraphNet, make_inputs

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
seeds = [11, 29, 67]


def batch(p, e=None, pooled=False):
    return torch.cat(
        [
            make_inputs(p[i : i + 64], e[i : i + 64] if e is not None else None, pooled)
            for i in range(0, len(p), 64)
        ]
    )


def cache(pooled=False):
    p = settings("fit")
    x = batch(p, pooled=pooled)
    v = settings("val")
    q = batch(v, pooled=pooled)
    y = traces("fit")
    scale = torch.tensor((y**2).mean((0, 2), keepdims=True) ** 0.5, dtype=torch.float32)
    torch.save(
        (
            x,
            torch.tensor(p[:, :2]).float(),
            torch.tensor(y).float() / scale,
            q,
            torch.tensor(v[:, :2]).float(),
            torch.tensor(traces("val")).float(),
            scale,
        ),
        "phase3/.cache-pool.pt" if pooled else "phase3/.cache-fit.pt",
    )


def perturb(k, j, n):
    return np.stack([traces(k + str(j) + str(i), n) for i in range(4)], 1)


def train(name, seed, data, steps=800):
    path = base / f"ck/{name}{seed}.pt"
    if path.exists():
        return
    x, p, y, v, g, target, scale = data
    torch.manual_seed(seed)
    model = GraphNet("graph" if name in ("paired", "secant") else name)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    best = np.inf
    history = []
    if name in ("paired", "secant"):
        ref = torch.tensor(perturb("fit", 0, 48)).float() / scale
        direction = torch.tensor([[0.04, 0], [-0.04, 0], [0, 0.04], [0, -0.04]])
    start = time.perf_counter()
    for step in range(1, steps + 1):
        if (step - 1) % 64 == 0:
            batches = iter(torch.randperm(1024).split(16))
        idx = next(batches)
        opt.zero_grad()
        if name in ("paired", "secant") and step % 4 == 0:
            k = torch.randint(48, (4,))
            z = model(
                x[k].repeat_interleave(4, 0), (p[k, None] + direction).flatten(0, 1)
            ).reshape(4, 4, 2, 80)
            r = z - ref[k]
            loss = r.square().mean()
            if name == "secant":
                loss = loss + 2 * (r[:, ::2] - r[:, 1::2]).square().mean()
        else:
            loss = (model(x[idx], p[idx]) - y[idx]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 40 == 0:
            with torch.no_grad():
                a = (model(v, g) * scale).sum(1)
                z = target.sum(1)
                val = ((a - z).norm(dim=1) / z.norm(dim=1)).mean().item()
            history.append([step, loss.item(), val])
            if val < best:
                state = copy.deepcopy(model.state_dict())
                best = val
                at = step
    info = {
        "model": name,
        "seed": seed,
        "seconds": time.perf_counter() - start,
        "params": sum(t.numel() for t in model.parameters()),
        "best": best,
        "step": at,
        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(info), flush=True)
    torch.save(
        {"state": state, "info": info, "scale": scale, "history": history},
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)


def load(name, seed):
    f = torch.load(base / f"ck/{name}{seed}.pt", weights_only=True)
    model = GraphNet("graph" if name in ("paired", "secant") else name)
    model.load_state_dict(f["state"])
    return model.eval().requires_grad_(False), f["scale"]


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache("pool" in sys.argv)
    else:
        data = torch.load(
            "phase3/.cache-pool.pt" if "pool" in sys.argv else "phase3/.cache-fit.pt",
            weights_only=True,
        )
        for seed in map(int, sys.argv[1].split(",")):
            for name in sys.argv[2:]:
                train(name, seed, data)
