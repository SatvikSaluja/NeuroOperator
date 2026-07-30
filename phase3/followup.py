"""Diagnostic follow-up, equal candidate sets across solvers."""

import json
import time

import numpy as np
import torch
from assess import base, ci, effects, out, seeds, settings, table, traces
from fit import perturb
from inference import quantile
from multifidelity import Correction
from sensitivity import compare, secant

from inverse import posterior


def correction():
    scale = np.load(out / "multifidelity.npz")["scale"]
    both = []
    top = []
    for k, nets, c in [("residual", both, 2), ("upper", top, 1)]:
        for seed in seeds:
            net = Correction(c)
            net.load_state_dict(
                torch.load(base / f"ck/mf{k}{seed}.pt", weights_only=True)["state"]
            )
            nets.append(net.eval())

    @torch.no_grad()
    def predict(x, constrained=True):
        z = torch.tensor(x / scale, dtype=torch.float32)
        q = z + sum(m(z) for m in both) / 3
        if constrained:
            q[:, :1] = z[:, :1] + sum(m(z[:, :1]) for m in top) / 3
        return q.numpy() * scale

    return predict


def main():
    correct = correction()
    a = correct(traces("lownew"))
    b = correct(traces("lowswap"))
    np.testing.assert_allclose(
        a, np.load(out / "multifidelity.npz")["constrained"], atol=1.0e-8
    )
    table(
        "struct_effects.csv",
        effects([traces("new"), traces("swap")], {"constrained": (a, b)}),
    )
    t = perturb("lownew", 0, 24)
    d = secant(correct(t.reshape(-1, 2, 80)).reshape(t.shape), 0.04)
    table(
        "struct_sensitivity.csv",
        compare("constrained", "fd.04", d, secant(perturb("new", 0, 24), 0.04)),
    )
    n = 24
    p = settings("new")[:n]
    saved = np.load(out / "posterior.npz")
    obs = saved["obs"][:n]
    bank = np.stack(
        [np.load(base / f"data/bank_{i}.npz")["y"][:, :320:4] for i in range(n * 16)]
    )
    grid = np.array(
        [[i, j] for i in [0.7, 0.9, 1.1, 1.3] for j in [0.7, 0.9, 1.1, 1.3]]
    )
    pred = {"coarse": bank, "joint": correct(bank, False), "constrained": correct(bank)}
    x = {k: v.sum(1).reshape(n, 16, 80) for k, v in pred.items()}
    # Original grid centers are .65 + .10*i. Re-evaluate at .70 + .20*i.
    from assess import batch, ensemble, patterns
    from eval2 import configs, predict

    e = patterns("new", n)
    candidates = np.repeat(p, 16, axis=0)
    candidates[:, :2] = np.tile(grid, (n, 1))
    for name in ["B", "C", "H"]:
        x[name] = (
            predict(configs[name], candidates, seeds, np.repeat(e, 16, axis=0))
            .mean(0)
            .sum(1)
            .reshape(n, 16, 80)
        )
    f = ensemble("graph")
    x["graph"] = (
        f(
            batch(candidates, np.repeat(e, 16, axis=0)),
            torch.tensor(candidates[:, :2]).float(),
        )
        .sum(1)
        .numpy()
        .reshape(n, 16, 80)
    )
    rows = []
    todo = []
    raw = {}
    for name, v in x.items():
        post = np.stack([posterior(y, z[:, 20:76:4], 0.001) for y, z in zip(obs, v)])
        m = post @ grid
        err = abs(m - p[:, None, :2])
        loss = err.mean((1, 2))
        if name == "coarse":
            ref = loss
        dl, dh = ci(loss - ref)
        lo, hi = ci(loss)
        left, right = quantile(post, grid, 0.05), quantile(post, grid, 0.95)
        hit = ((p[:, None, :2] >= left) & (p[:, None, :2] <= right)).mean((0, 1))
        rows.append(
            {
                "model": name,
                "mae": loss.mean(),
                "lo": lo,
                "hi": hi,
                "a": err[:, :, 0].mean(),
                "b": err[:, :, 1].mean(),
                "delta": (loss - ref).mean(),
                "lower": dl,
                "upper": dh,
                "cover_a": hit[0],
                "cover_b": hit[1],
            }
        )
        raw[name] = post
        if name in ("coarse", "constrained"):
            for i in range(n):
                todo.append(
                    ["confirm" + name, i, m[i, 0].tolist() + p[i, 2:].tolist(), 0.025]
                )
    table("small_inverse.csv", rows)
    np.savez_compressed(out / "small_posterior.npz", **raw)
    (base / "confirm.json").write_text(json.dumps(todo))


def replay():
    y = traces("new", 24).sum(1)
    for k in ("coarse", "constrained"):
        q = traces("confirm" + k, 24).sum(1)
        err = np.linalg.norm(q - y, axis=1) / np.linalg.norm(y, axis=1)
        if k == "coarse":
            ref = err
        print(k, err.mean(), ci(err), "paired", ci(err - ref))
    model = correction()
    x = traces("lownew", 1)
    ts = []
    for i in range(60):
        start = time.perf_counter()
        model(x)
        ts.append(time.perf_counter() - start)
    print("constrained correction ms", np.median(ts[10:]) * 1000)


if __name__ == "__main__":
    import sys

    if "check" in sys.argv:
        replay()
    else:
        main()
