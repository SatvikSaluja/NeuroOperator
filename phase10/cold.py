"""Locked cold adaptation. See COLD_RETRAIN.md."""

import sys
from pathlib import Path

sys.path.insert(0, "phase8")
import shared

shared.P = Path("phase10")
shared.C = Path("phase10/cache")
shared.C.mkdir(parents=True, exist_ok=True)
from cell import dataset, forward, load
from shared import C, check, features, np, save, stack, torch
from common import metrics

torch.set_num_threads(1)
seed = int(sys.argv[2])
arm = sys.argv[3]
ckpt = C / f"cold-fit-{seed}.pt"
if arm == "fit":
    import time

    d0 = stack("L5train", 64, Path("phase8/cache"))
    p0 = d0["p"].repeat(4, 0)
    x0 = features(np.vstack(d0["x"]), p0)
    y0 = torch.FloatTensor((np.vstack(d0["y"]) + 65) / 30)
    cases = [np.load(f"phase8/cache/depth{i}.npz") for i in range(448)]
    xx = np.stack([z["x"] for z in cases])
    pp = np.stack([z["p"] for z in cases])
    yy = np.stack([z["y"] for z in cases])
    for z in cases:
        z.close()
    x1 = features(np.vstack(xx), pp.repeat(4, 0))
    y1 = np.vstack(yy)
    x, y = torch.cat([x0, x1]), torch.cat([y0, torch.FloatTensor((y1 + 65) / 30)])
    net = load("adapt", seed, True)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    start = 0
    history = []
    elapsed = 0.0
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        start, history, elapsed = state["step"], state["hist"], state["seconds"]
        net.load_state_dict(state["state"])
        opt.load_state_dict(state["opt"])
    t0 = time.perf_counter()
    for step in range(start, 7200):
        check()
        ids = np.random.default_rng([seed, step]).integers(len(x), size=16)
        opt.param_groups[0]["lr"] = float(
            0.0001 + 0.00095 * (1 + np.cos(np.pi * step / 7199))
        )
        output = forward(net, "adapt", (x[ids], None, None, None))[0]
        loss = torch.nn.functional.mse_loss(output, y[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            state = dict(
                step=step + 1,
                hist=history,
                seconds=elapsed + time.perf_counter() - t0,
                state=net.state_dict(),
                opt=opt.state_dict(),
            )
            save(ckpt, lambda f: torch.save(state, f))
    sys.exit()

state = torch.load(ckpt, weights_only=True)
assert state["step"] == 7200
net = load("adapt", seed, True).eval()
net.load_state_dict(state["state"])
cases = [np.load(f"phase8/cache/long9{i}.npz") for i in range(448, 576)]
xx = np.stack([z["x"] for z in cases])
pp = np.stack([z["p"] for z in cases])
y = np.vstack([z["y"] for z in cases])
for z in cases:
    z.close()
x = features(np.vstack(xx), pp.repeat(4, 0))
with torch.no_grad():
    pred = forward(net, "adapt", (x, None, None, None))[0].numpy() * 30 - 65
save(C / f"cold-pred-{seed}.npz", lambda f: np.savez_compressed(f, pred=pred, y=y))
rows = []
for k, drive in enumerate(("step", "ramp", "noise", "synaptic", "all")):
    idx = slice(k, None, 4) if k < 4 else slice(None)
    rows.append(
        dict(
            seed=seed,
            drive=drive,
            seconds=state["seconds"],
            **{
                key: metrics(pred[idx], y[idx])[key]
                for key in ("mV", "relative", "F1", "F05", "F2", "countMAE")
            },
        )
    )
    import csv

with (C / f"cold-scores-{seed}.csv").open("w") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
