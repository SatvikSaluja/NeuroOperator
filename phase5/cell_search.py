"""Shared cell weights and auxiliary supervision controls. Never read the final cohort."""

import copy
import time
from functools import lru_cache

import torch
from cells import Cells, load_cells
from common import LOG, MODELS, ROOT, atomic, lock, log, resources
from search import guard, measure


@lru_cache(maxsize=1)
def data(n, count):
    return load_cells("train", count, n), load_cells("val", 128, n)


class Sum(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, g):
        return self.model(x, g).sum(2)


def construct(cfg):
    return Cells(
        cfg["n"],
        mode=cfg["mode"],
        spectral=cfg["spectral"],
        width=cfg.get("width", 16),
        depth=cfg.get("depth", 3),
    )


def train(cfg, stop, provider=data):
    p = MODELS / (cfg["name"] + ".pt")
    current = torch.load(p, weights_only=True) if p.exists() else None
    if current:
        assert current["cfg"] == cfg
        if current["step"] >= cfg["steps"]:
            return
    seed = cfg["seed"]
    n = cfg["n"]
    (x, g, y), (v, d, u) = provider(n, cfg["count"])
    torch.manual_seed(seed)
    m = construct(cfg)
    lr = cfg.get("lr", 0.003)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    steps = cfg["steps"]
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
    hist = []
    best = None
    start = 0
    sec = 0.0
    if current:
        m.load_state_dict(current["model"])
        opt.load_state_dict(current["opt"])
        sch.load_state_dict(current["sch"])
        torch.set_rng_state(current["rng"])
        hist = current["history"]
        best = current["best"]
        start = current["step"]
        sec = current["seconds"]
    else:
        m.normalize(x, y)
        m.local_scale.mul_(cfg.get("residual", 1.0))
    before = time.perf_counter()
    for step in range(start + 1, steps + 1):
        m.train()
        idx = torch.randint(len(y), (8,))
        loss = m.objective(
            x[idx],
            g[idx],
            y[idx],
            cfg["aux"] * cfg.get("residual", 1.0) ** 2,
            cfg.get("loss", "relative"),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 80 == 0:
            metrics = measure(Sum(m), (v, d, u.sum(2)))
            hist.append(dict(step=step, loss=loss.item(), **metrics))
            if best is None or metrics["rel"] < best["rel"]:
                best = dict(step=step, weights=copy.deepcopy(m.state_dict()), **metrics)
            elapsed = sec + time.perf_counter() - before
            record = {
                "step": step,
                "seconds": elapsed,
                "cfg": cfg,
                "model": m.state_dict(),
                "opt": opt.state_dict(),
                "sch": sch.state_dict(),
                "rng": torch.get_rng_state(),
                "history": hist,
                "best": best,
            }
            torch.save(record, p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
            atomic(
                LOG / "cell-current.json",
                dict(name=cfg["name"], step=step, seconds=elapsed, **metrics),
            )
            guard(stop)
    print(
        cfg["name"], best["step"], round(best["rel"], 5), round(elapsed, 1), flush=True
    )
    log("cell_fit", config=cfg, seconds=elapsed, rel=best["rel"])


def main():
    stop = time.monotonic() + 1600
    for i, (mode, aux, spec) in enumerate(
        [
            ("dip", 1, False),
            ("volt", 1, False),
            ("receptor", 1, False),
            ("full", 1, False),
            ("full", 0, False),
            ("full", 1, True),
        ]
    ):
        if not resources()["workers"] or (ROOT / "STOP").exists():
            break
        train(
            {
                "n": 20,
                "count": 1024,
                "seed": 11,
                "steps": 800,
                "mode": mode,
                "aux": aux,
                "spectral": spec,
                "name": "recipient" + str(i),
            },
            stop,
        )


if __name__ == "__main__":
    with lock("aux"):
        main()
