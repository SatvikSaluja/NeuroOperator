"""Matched B and C candidates at each new realized schedule. No HNN bank reuse."""

import json

import numpy as np
from eval2 import configs, seeds
from events import events
from study import key, out, predict, read, root

from evaluate import ci
from inverse import posterior


def main():
    p, y = read("test")
    e = np.stack([events(v) for v in p])
    rng = np.random.default_rng(223)
    obs = y[:, :, ::2].sum(1)[:, 20:76:4]
    noise = rng.normal(0, 0.001, (64, 16, 14))
    grid = read("grid0")[0][:, :2]
    a = np.repeat(p, 64, axis=0)
    a[:, :2] = np.tile(grid, (64, 1))
    rows = []
    pred = {}
    for k in ["B", "C"]:
        if not key(configs[k], 67).exists():
            continue
        banks = (
            predict(configs[k], a, seeds, np.repeat(e, 64, axis=0))
            .mean(0)
            .sum(1)
            .reshape(64, 64, 80)
        )
        post = np.stack(
            [
                posterior(z + r, b[:, 20:76:4], 0.001)
                for z, r, b in zip(obs, noise, banks)
            ]
        )
        pred[k] = post
        m = post @ grid
        for i in range(64):
            if k in ("B", "C"):
                rows.append(
                    ["mix" + k, i, m[i, 0].tolist() + p[i, 2:].tolist(), int(p[i, 4])]
                )
        ae = abs(m - p[:, None, :2])
        loss = ae.mean((1, 2))
        pred[k + "loss"] = loss
        print(k, ae.mean((0, 1)), loss.mean(), ci(loss))
    print(
        "B-C", np.mean(pred["Bloss"] - pred["Closs"]), ci(pred["Bloss"] - pred["Closs"])
    )
    print("prior mean", abs(p[:, :2] - 1).mean())
    np.savez_compressed(out / "new_posterior.npz", **pred)
    (root / "mixed.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
