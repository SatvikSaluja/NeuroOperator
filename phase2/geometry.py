"""Spatial follow-up on an independent cohort, no tuning."""

import numpy as np
from eval2 import seeds, summary, write
from events import events
from study import out, predict, read

from evaluate import ci, metrics, threshold
from inverse import posterior


def main():
    p, y = read("fresh", 64)
    pc, yc = read("cal")
    ref = y[:, :, ::2]
    z = ref.sum(1)
    e = np.stack([events(v) for v in p])
    rows = []
    raw = {"y": ref}
    loss = {}
    inv = {}
    grid = read("grid0")[0][:, :2]
    candidates = np.repeat(p, 64, axis=0)
    candidates[:, :2] = np.tile(grid, (64, 1))
    noise = np.random.default_rng(4321).normal(0, 0.001, (64, 16, 14))
    for k in ["pop", "radius", "arrival", "cell"]:
        config = f"B-{k}-hybrid-1024-mse-80"
        q = predict(config, p, seeds, e).mean(0)
        raw[k] = q
        loss[k] = metrics(q, ref)["rel"]
        cal = predict(config, pc, seeds).mean(0)
        r = threshold(abs((cal - yc[:, :, ::2]).sum(1)).max(1), 0.9)
        lib = (
            predict(config, candidates, seeds, np.repeat(e, 64, axis=0))
            .mean(0)
            .sum(1)
            .reshape(64, 64, 80)
        )
        probs = np.stack(
            [
                posterior(a[20:76:4] + n, b[:, 20:76:4], 0.001)
                for a, n, b in zip(z, noise, lib)
            ]
        )
        mae = abs(probs @ grid - p[:, None, :2])
        inv[k] = mae.mean((1, 2))
        raw["posterior_" + k] = probs
        rows.append(
            dict(
                **summary("fresh", k, q, ref),
                mse_ratio=np.mean((z - q.sum(1)) ** 2) / np.mean(z * z),
                coverage=np.mean(abs(z - q.sum(1)).max(1) <= r),
                width=2 * r,
                maeA=mae[:, :, 0].mean(),
                maeB=mae[:, :, 1].mean(),
                gainMAE=mae.mean(),
            )
        )
        for var in [loss, inv]:
            d = var[k] - var["pop"]
            print(k, "wave" if var is loss else "inverse", d.mean(), ci(d))
    write("geometry.csv", rows)
    np.savez_compressed(out / "geometry.npz", **raw)
    y = read("test")[1][:, :, ::2].sum(1)
    rng = np.random.default_rng(9)
    j = rng.integers(0, 64, (3000, 64))
    for k in ["perm", "radius"]:
        w = read(k, 64)[1][:, :, ::2].sum(1)
        delta = ((w - y) ** 2).mean(1)
        denom = (w * w + y * y).mean(1)
        print(
            k,
            "floor ratio",
            delta.mean() / denom.mean(),
            np.quantile(delta[j].sum(1) / denom[j].sum(1), [0.025, 0.975]),
        )
    for k in ["A", "B", "H", "C"]:
        data = np.load(out / "predictions.npz")
        y = data["truth_" + ("A" if k == "A" else "") + "test"].sum(1)
        q = data[k + "_test"].mean(0).sum(1)
        print(k, "pooled risk", np.mean((q - y) ** 2) / np.mean(y * y))


if __name__ == "__main__":
    main()
