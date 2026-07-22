"""Unobserved event times. Test at independent repeated settings."""

import numpy as np
from align import warp
from eval2 import configs, seeds, width_model, write
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from study import arrays, out, predict, read

from evaluate import norm


def sample_events(p, rng):
    e = np.full((len(p), 69), -1000.0)
    e[:, :24] = p[:, 2, None] + rng.normal(0, 2.47, (len(p), 24))
    e[:, 24:45] = p[:, 3, None] + rng.normal(0, 3.85, (len(p), 21))
    e[(e <= 0) | (e > 80)] = -1000.0
    return e


def assess(draws, truth):
    """cases x draws x time. Proper scores for empirical distributions."""
    mu = draws.mean(1)
    m = truth.mean(1)
    var = draws.var(1, ddof=1)
    truevar = truth.var(1, ddof=1)
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=1)
    power = lambda y: np.sum(abs(np.fft.rfft(y, axis=-1)[:, :, 1:]) ** 2, axis=2)
    energy = []
    crps = []
    cov = []
    ripple = []
    for x, y in zip(draws, truth):
        energy.append(cdist(x, y).mean() - 0.5 * cdist(x, x).mean())
        crps.append(abs(x[:, None] - y).mean() - 0.5 * abs(x[:, None] - x).mean())
        cov.append(np.cov(x.T) - np.cov(y.T))
        ripple.append(wasserstein_distance(abs(x).max(1), abs(y).max(1)))
    return {
        "mean_rel": (norm(mu - m) / norm(m)).mean(),
        "variance_ratio": var.mean() / truevar.mean(),
        "cov_error": np.linalg.norm(np.mean(cov, 0))
        / np.linalg.norm(np.mean([np.cov(y.T) for y in truth], 0)),
        "power_ratio": power(draws).mean() / power(truth).mean(),
        "peak_w1": np.mean(ripple),
        "coverage": ((truth >= lo[:, None]) & (truth <= hi[:, None])).mean(),
        "width": (hi - lo).mean(),
        "energy": np.mean(energy),
        "crps": np.mean(crps),
    }


def main():
    p, y = read("test", 32)
    truth = np.stack([y] + [read("repeat" + str(i), 32)[1] for i in range(7)], 1)[
        :, :, :, ::2
    ].sum(2)
    x, t = arrays("B", 1024)
    rng = np.random.default_rng(321)
    reps = 32
    repeated = np.repeat(p, reps, axis=0)
    raw = {"truth": truth}
    # Neither random draws nor nominal predictions use evaluation seeds.
    members = predict(configs["C"], p, seeds).sum(2)
    mu = members.mean(0)
    raw["mean"] = np.repeat(mu[:, None], reps, axis=1)
    raw["ensemble"] = members.transpose(1, 0, 2)
    v, w = read("valid")
    vm = predict(configs["C"], v, seeds).mean(0).sum(1)
    err = w[:, :, ::2].sum(1) - vm
    sd = width_model(vm, w[:, :, ::2].sum(1))(mu)
    raw["diagonal"] = mu[:, None] + sd[:, None] * rng.normal(size=raw["mean"].shape)
    # Colored residual model: empirical temporal correlations with shrinkage.
    correlation = np.corrcoef(err.T)
    L = np.linalg.cholesky(0.85 * correlation + 0.15 * np.eye(80))
    raw["colored"] = mu[:, None] + sd[:, None] * (
        rng.normal(size=raw["mean"].shape) @ L.T
    )
    samples = sample_events(repeated, rng)
    raw["eventMC"] = (
        predict(configs["B"], repeated, seeds, samples)
        .mean(0)
        .sum(1)
        .reshape(32, reps, 80)
    )
    # Sample complete nearby trajectories. Align on proximal schedule to avoid
    # blurring onset. Preserve the natural event variability of the library.
    scale = [0.8, 0.8, 8, 10]
    idx = np.argsort(cdist(p[:, :4] / scale, x[:, :4] / scale), axis=1)[
        :, :reps
    ].flatten()
    raw["neighbors"] = (
        warp(t[idx], x[idx, 2] - repeated[:, 2])[:, :, ::2].sum(1).reshape(32, reps, 80)
    )
    rows = [dict(model=k, **assess(q, truth)) for k, q in raw.items() if k != "truth"]
    write("distribution.csv", rows)
    np.savez_compressed(out / "draws.npz", **raw)
    var = truth.var(1, ddof=1).mean()
    print(
        "new variance fraction",
        var / (truth**2).mean(),
        "nominal excess",
        (((truth - mu[:, None]) ** 2).mean() - var) / (truth**2).mean(),
    )
    print(
        "variance discrepancy empirical independent halves",
        np.linalg.norm(np.mean([np.cov(y[:4].T) - np.cov(y[4:].T) for y in truth], 0))
        / np.linalg.norm(np.mean([np.cov(y.T) for y in truth], 0)),
    )


if __name__ == "__main__":
    main()
