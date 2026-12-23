"""Frozen scale training pool. Save the optimizer, RNG and model at every epoch."""

from pathlib import Path
from time import perf_counter

from base import cfg, guard, log, np, root, save
from feedback_train import features, model, models, torch

START = cfg.get("start_updates", 576)
assert START in (576, 2304)
PERIOD = START // 48


def key(c, s, k):
    if k == 2304 and START == 2304:
        return root / f"long-v1/models/{c}-{s}-2304.pt"
    if k == 576:
        return root / f"scale-v1/models/matched1536-{c}-{s}.pt"
    return models / f"{c}-{s}-{k}.pt"


def inputs():
    pairs = []
    for i in range(1536):
        with np.load(root / f"scale-v1/data/pair-{i:04}.npz") as d:
            pairs.append((d["x"] + d["standard_in"], d["p"], d["standard"]))
    x, p, y = map(np.stack, zip(*pairs))
    return [
        (
            features(x[:, c], p[:, c]),
            torch.tensor((y[:, c] + 65) / 30, dtype=torch.float32),
        )
        for c in [0, 1]
    ]


def train():
    data = inputs()
    for s in cfg["seeds"]:
        for c, (x, y) in enumerate(data):
            if key(c, s, 4 * START).exists():
                continue
            f = models / f"last-{c}-{s}.pt"
            state = torch.load(f if f.exists() else key(c, s, START), weights_only=True)
            m = model(c, "original", s).train()
            m.load_state_dict(state["weights"])
            opt = torch.optim.AdamW(m.parameters(), lr=0.0003)
            torch.manual_seed(99000 + s)
            epoch = 0
            history = []
            elapsed = 0.0
            if f.exists():
                epoch = state["epoch"]
                history = state["loss"]
                elapsed = state["seconds"]
                opt.load_state_dict(state["optimizer"])
                torch.set_rng_state(state["rng"])
            for i in range(epoch, 3 * PERIOD):
                guard()
                bat = Path("/sys/class/power_supply/BAT1/capacity")
                if bat.exists() and int(bat.read_text()) < 35:
                    raise RuntimeError("battery reserve")
                start = perf_counter()
                opt.param_groups[0]["lr"] = float(
                    0.00003 + 0.00027 * (1 + np.cos(np.pi * i / (3 * PERIOD - 1))) / 2
                )
                loss = []
                for j in torch.randperm(len(x)).split(32):
                    opt.zero_grad()
                    cost = (m(x[j]) - y[j]).square().mean()
                    cost.backward()
                    torch.nn.utils.clip_grad_norm_(
                        m.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    loss.append(cost.item())
                elapsed += perf_counter() - start
                history.append(float(30 * np.sqrt(np.mean(loss))))
                snap = dict(
                    weights=m.state_dict(),
                    seconds=elapsed,
                    epoch=i + 1,
                    loss=history,
                    rng=torch.get_rng_state(),
                    optimizer=opt.state_dict(),
                )
                if i + 1 in (PERIOD, 3 * PERIOD):
                    steps = START + 48 * (i + 1)
                    save(key(c, s, steps), lambda w: torch.save(snap, w))
                    log("checkpoint", steps=steps, cell=c, seed=s, seconds=elapsed)
                save(f, lambda w: torch.save(snap, w))
                print(s, c, i + 1, history[-1], flush=True)


if __name__ == "__main__":
    train()
