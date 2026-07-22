import json

import numpy as np
from eval2 import configs, original, seeds, write
from scipy.ndimage import maximum_filter
from scipy.special import entr
from study import key, out, predict, read, root

from evaluate import ci, norm
from inverse import observe, posterior


def sensitivity(y, layer):
    a = y.reshape(8, 8, 2, 80)[:, :, :, 20:76:4]
    z = a.sum(2) if layer == "sum" else a[:, :, layer]
    da, db = np.gradient(z, 0.1, axis=(0, 1))
    J = np.stack([da, db], -1)[1:-1, 1:-1] / 0.001
    sv = np.linalg.svd(J, compute_uv=False)
    with np.errstate(divide="ignore"):
        ratio = sv[:, :, 0] / np.where(sv[:, :, 1] < 1e-10, 0, sv[:, :, 1])
    return {
        "smax": np.median(sv[:, :, 0]),
        "smin": np.median(sv[:, :, 1]),
        "condition": np.median(ratio),
        "normA": np.median(norm(J[..., 0])),
        "normB": np.median(norm(J[..., 1])),
        "interaction": np.mean(np.diff(np.diff(z, axis=0), axis=1) ** 2) ** 0.5,
    }


def main():
    theta, grid = read("grid0")
    truth, test = read("off0")
    truth = truth[:, :2]
    grid = grid[:, :, ::2]
    test = test[:, :, ::2]
    real = grid.sum(1)
    banks = {"hnn": grid, "old": original("B", theta).mean(0)}
    for k in ("A", "B", "C"):
        banks[k] = predict(configs[k], theta, seeds).mean(0)
    if key(configs["H"], 67).exists():
        banks["H"] = predict(configs["H"], theta, seeds).mean(0)
    # Diagnostic structural projection: L5 inhibition has no path to L2.
    for k in ["A", "B"]:
        projection = banks[k].copy().reshape(8, 8, 2, 80)
        projection[:, :, 0] = projection[:, :, 0].mean(1, keepdims=True)
        banks[k + "projected"] = projection.reshape(64, 2, 80)
    assert np.ptp(grid[:, 0].reshape(8, 8, 80), axis=1).max() < 1.0e-12
    rows = []
    slopes = []
    raw = {}
    replays = []
    for model, y in banks.items():
        for layer in ("sum", 0, 1):
            slopes.append(dict(model=model, layer=layer, **sensitivity(y, layer)))
        for mode in ["sum", "L2", "L5", "layers", "dense", "pca"]:

            def measure(z, mode=mode):
                if mode in ["L2", "L5"]:
                    return z[:, 0 if mode == "L2" else 1, 20:76:4]
                return observe(
                    z[None], mode if mode in ["dense", "layers"] else "single"
                )

            obs = measure(test)
            lib = measure(y)
            noise = np.random.default_rng(919).normal(
                size=(16 * len(test), obs.shape[1])
            )
            x = np.tile(obs, (16, 1)) + 0.001 * noise
            if mode == "pca":
                # Matched simulator-only linear summary, no posterior network.
                ref = measure(grid)
                W = np.linalg.svd(ref - ref.mean(0), full_matrices=False)[2][:4].T
                x, lib = x @ W, lib @ W
            post = posterior(x, lib, 0.001)
            mu = post @ theta[:, :2]
            target = np.tile(truth, (16, 1))
            ae = abs(mu - target)
            loss = ae.reshape(16, 32, 2).mean((0, 2))
            pick = post.argmax(1)
            z = np.tile(test.sum(1), (16, 1))
            err = norm(real[pick] - z) / norm(z)
            pe = abs(theta[pick, :2] - target).mean(1)
            mass = post.reshape(-1, 8, 8)
            peaks = (mass == maximum_filter(mass, size=(1, 3, 3))) & (mass > 0.05)
            lo, hi = ci(loss)
            rows.append(
                {
                    "model": model,
                    "mode": mode,
                    "bank_rel": (norm(y.sum(1) - real) / norm(real)).mean(),
                    "mae": loss.mean(),
                    "lo": lo,
                    "hi": hi,
                    "a": ae[:, 0].mean(),
                    "b": ae[:, 1].mean(),
                    "map_replay": err.mean(),
                    "low_wave_high_gain": np.mean((err < 0.25) & (pe > 0.15)),
                    "multiple": (peaks.sum((1, 2)) > 1).mean(),
                    "entropy": entr(post).sum(1).mean(),
                }
            )
            if mode == "sum":
                raw[model] = post
                raw[model + "loss"] = loss
                if model in ["A", "B"]:
                    for i, (a, b) in enumerate(mu[:32]):
                        replays.append(
                            ["replay" + model, i, [a, b, 26.0, 52.0, 99999, 0], 99999]
                        )
    write("inverse.csv", rows)
    write("sensitivity.csv", slopes)
    np.savez_compressed(out / "posterior.npz", **raw)
    (root / "replay.json").write_text(json.dumps(replays))


if __name__ == "__main__":
    main()
