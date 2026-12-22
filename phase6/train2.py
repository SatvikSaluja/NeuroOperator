"""Paired GRU acquisition study. Old split keys are explicitly isolated."""

import time
from functools import lru_cache

import numpy as np
import torch
from base import T, cfg, guard, load, log, root, save
from fit import Net, features, models
from torch.nn import functional as F


def old(s):
    n = {"train": 512, "validation": 96}[s]
    d = []
    for i in range(n):
        with np.load(root / f"cells-v1/data/{s}-{i:04}.npz") as r:
            d.append({k: r[k] for k in ["x", "p", "y"]})
    return {k: np.stack([q[k] for q in d]) for k in d[0]}


def make_steps(d, c, arm, near=False):
    amp = d[arm + "_amp"][:, :, c]
    y = d[arm + "_y"][:, :, c]
    if near:
        amp, y = amp[:, -2:], y[:, -2:]
    x = np.zeros((amp.size, 3, T))
    x[:, 0, 12:112] = amp.reshape(-1, 1)
    p = np.repeat(d["p"][:, c], amp.shape[1], 0)
    return x, p, y.reshape(-1, T)


@lru_cache(None)
def sets(c, arm):
    def arr(s):
        d = old(s)
        x, p, y = [d[k][:, c] for k in ["x", "p", "y"]]
        xn, pn, yn = make_steps(
            load(s), c, arm if s == "train" else "target", s != "train"
        )
        return features(np.concatenate([x, xn]), np.concatenate([p, pn])), torch.tensor(
            (np.concatenate([y, yn]) + 65) / 30, dtype=torch.float32
        )

    return arr("train"), arr("validation")


def file(c, arm, seed):
    return models / f"{c}-{arm}-{seed}.pt"


def train(c, arm, seed):
    f = file(c, arm, seed)
    s = (
        torch.load(f, weights_only=True)
        if f.exists()
        else dict(epoch=0, history=[], seconds=0.0)
    )
    if s["epoch"] == cfg["epochs"]:
        return
    guard()
    (x, y), (v, t) = sets(c, arm.split("_")[0])
    assert x.shape[0] == 896
    torch.manual_seed(seed)
    m = Net("gru", cfg["width"])
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    if s["epoch"]:
        m.load_state_dict(s["state"])
        opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["rng"])
    then = time.monotonic()
    base = s["seconds"]
    for epoch in range(s["epoch"], cfg["epochs"]):
        guard()
        opt.param_groups[0]["lr"] = float(
            0.0002 + 0.0028 * (1 + np.cos(np.pi * epoch / cfg["epochs"])) / 2
        )
        for j in torch.randperm(len(x)).split(cfg["batch"]):
            opt.zero_grad()
            a = m(x[j])
            loss = (a - y[j]).square().mean()
            if arm.endswith("_spike"):
                # Extra voltage classification term over all time bins. Positive = V >= 0 mV.
                loss = loss + 0.35 * F.binary_cross_entropy_with_logits(
                    (30 * a - 65) / 8,
                    (30 * y[j] >= 65).float(),
                    pos_weight=torch.tensor(5.0),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            err = ((m(v) - t) * 30).square()
            s["history"].append(
                [err[:96].mean().sqrt().item(), err[96:].mean().sqrt().item()]
            )
        if (epoch + 1) % 5 == 0 or epoch + 1 == cfg["epochs"]:
            s.update(
                epoch=epoch + 1,
                state=m.state_dict(),
                opt=opt.state_dict(),
                rng=torch.get_rng_state(),
                seconds=base + time.monotonic() - then,
            )
            save(f, lambda w: torch.save(s, w))
    log("fit", model=f.stem, seconds=s["seconds"], validation=s["history"][-1])
    print(f.stem, round(s["seconds"], 2), s["history"][-1], flush=True)


def model(c, arm, seed):
    m = Net("gru", cfg["width"])
    if arm == "original":
        f = root / f"cells-v1/models/{c}-gru-{seed}-24-512-all.pt"
        m.load_state_dict(torch.load(f, weights_only=True)["best"])
    else:
        s = torch.load(file(c, arm, seed), weights_only=True)
        assert s["epoch"] == cfg["epochs"]
        m.load_state_dict(s["state"])
    return m.eval()


if __name__ == "__main__":
    for suffix in ["", "_spike"]:
        for seed in cfg["seeds"]:
            for c in [0, 1]:
                for arm in ["random", "target"]:
                    train(c, arm + suffix, seed)
