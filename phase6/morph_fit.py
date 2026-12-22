"""Equal-budget conditioning controls for the held-out L2 model family."""

import copy
import sys
import time

from base import T, cfg, guard, load, log, np, save
from fit import Net, features, models, nn, torch

arms = ["blind", "physical", "probe", "proxy"]


def descriptor(d, arm, coef):
    if arm == "blind":
        return np.zeros_like(d["scale"])
    if arm == "physical":
        return d["scale"]
    if arm == "probe":
        return d["probe"]
    assert arm == "proxy"
    return np.column_stack(
        (
            np.c_[d["scale"], np.ones(len(d["scale"]))] @ coef,
            np.zeros((len(d["scale"]), 5)),
        )
    )


def constants(tr):
    coef = np.linalg.lstsq(
        np.c_[tr["scale"], np.ones(len(tr["scale"]))], tr["probe"][:, 3], rcond=None
    )[0]
    return {
        k: (
            coef,
            descriptor(tr, k, coef).mean(0),
            descriptor(tr, k, coef).std(0).clip(1e-7),
        )
        for k in arms
    }


def inputs(d, arm, stats):
    r = d["x"].reshape(-1, 3, T)
    base = features(r, np.ones((len(r), 4)))[:, [0, 1, 2, 7], :]
    coef, mu, sd = stats
    val = np.repeat((descriptor(d, arm, coef) - mu) / sd, d["x"].shape[1], axis=0)
    return torch.cat(
        [base, torch.tensor(val, dtype=torch.float32)[:, :, None].expand(-1, -1, T)],
        dim=1,
    )


def build():
    m = Net("gru", cfg["width"])
    m.lift = nn.Conv1d(10, cfg["width"], 1)
    return m


def file(arm, seed):
    return models / f"{arm}-{seed}.pt"


def train(arm, seed, tr, va, stats):
    f = file(arm, seed)
    s = (
        torch.load(f, weights_only=True)
        if f.exists()
        else dict(history=[], best=1e8, seconds=0)
    )
    if len(s["history"]) >= cfg["epochs"]:
        return
    torch.manual_seed(seed)
    m = build()
    o = torch.optim.AdamW(m.parameters(), lr=0.003)
    x, v = [inputs(d, arm, stats) for d in (tr, va)]
    y, t = [
        torch.tensor((d["y"].reshape(-1, T) + 65) / 30, dtype=torch.float32)
        for d in (tr, va)
    ]
    if s["history"]:
        m.load_state_dict(s["state"])
        o.load_state_dict(s["opt"])
        torch.set_rng_state(s["rng"])
    elapsed = s["seconds"]
    start = time.monotonic()
    for ep in range(len(s["history"]), cfg["epochs"]):
        guard()
        o.param_groups[0]["lr"] = float(
            0.0002 + 0.0028 * (1 + np.cos(np.pi * ep / cfg["epochs"])) / 2
        )
        for j in torch.randperm(len(x)).split(cfg["batch"]):
            o.zero_grad()
            loss = ((m(x[j]) - y[j]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            o.step()
        with torch.no_grad():
            r = ((m(v) - t).square().mean().sqrt() * 30).item()
        s["history"].append(r)
        if r < s["best"]:
            s.update(best=r, weights=copy.deepcopy(m.state_dict()), epoch=ep + 1)
        if (ep + 1) % 5 == 0 or ep + 1 == cfg["epochs"]:
            s.update(
                seconds=elapsed + time.monotonic() - start,
                state=m.state_dict(),
                opt=o.state_dict(),
                rng=torch.get_rng_state(),
            )
            save(f, lambda h: torch.save(s, h))
    log("fit", method=arm, seed=seed, validation=s["best"], seconds=s["seconds"])
    print(
        arm, seed, s["epoch"], round(s["best"], 3), round(s["seconds"], 1), flush=True
    )


if __name__ == "__main__":
    tr, va = load("train"), load("validation")
    stats = constants(tr)
    for arm in arms:
        train(arm, int(sys.argv[2]), tr, va, stats[arm])
