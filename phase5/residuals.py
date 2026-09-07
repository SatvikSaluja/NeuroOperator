"""Stage-zero diagnostics only. Oracle fits require targets, never scored as predictors."""

import json

import numpy as np
from common import ROOT, path
from plan import load


def error(x, y):
    return np.linalg.norm(x - y, axis=-1) / np.linalg.norm(y, axis=-1)


def profile(pred, true, p):
    x, y = pred.sum(1), true.sum(1)
    r = x - y
    e = error(x, y)
    # Exact Parseval partition in the full two-sided spectrum.
    a, b = np.fft.fft(x), np.fft.fft(y)
    sq = abs(a - b) ** 2
    mag = (abs(a) - abs(b)) ** 2
    fit = (x * y).sum(1) / (x * x).sum(1)
    bands = np.abs(np.fft.fftfreq(80, 1e-3))
    samples = np.stack(
        [
            np.fft.ifft(a * np.exp(2j * np.pi * d * np.fft.fftfreq(80))).real
            for d in np.arange(-1, 1.01, 0.025)
        ]
    )
    return {
        "rel": e.mean(),
        "median": np.median(e),
        "p90": np.quantile(e, 0.90),
        "L2": error(pred[:, 0], true[:, 0]).mean(),
        "L5": error(pred[:, 1], true[:, 1]).mean(),
        "oracle_gain": error(fit[:, None] * x, y).mean(),
        "oracle_circular_time_shift": error(samples, y).min(0).mean(),
        "magnitude_energy": mag.sum() / sq.sum(),
        "phase_energy": 1 - mag.sum() / sq.sum(),
        "high_freq_energy": sq[:, bands >= 200].sum() / sq.sum(),
        "early_energy": (r[:, :45] ** 2).sum() / (r * r).sum(),
        "by_gain": [[e[p[:, j] < 1].mean(), e[p[:, j] >= 1].mean()] for j in range(2)],
    }


def main():
    old = np.load("phase4/pred.npz")
    p = np.loadtxt("phase4/test.csv", delimiter=",")
    out = {
        k: profile(old[k][:32], old["truth"][:32], p)
        for k in ["coarse", "linear", "constrained", "memory"]
    }
    n = 64
    p = np.array(load()["schedules"]["val"][:n])

    def read(k, name):
        return np.stack([np.load(path("val", i, k))[name] for i in range(n)])

    y = read(40, "y")
    x = read(20, "native").astype(float)
    delays = np.arange(-10, 21)
    idx = np.arange(80) * 20
    candidates = x[:, :, np.clip(idx + delays[:, None], 0, x.shape[-1] - 1)].transpose(
        2, 0, 1, 3
    )
    per = error(candidates.sum(2), y.sum(1))
    best = per.mean(1).argmin()
    out["validation_raw"] = profile(x[:, :, ::20], y, p)
    out["validation_offset_scan"] = {
        "n": n,
        "ms": float(delays[best]) / 20,
        "best_on_same_val": per[best].mean(),
        "oracle_per_case": per.min(0).mean(),
        "curve": per.mean(1).tolist(),
    }
    out["validation_aligned"] = profile(candidates[best], y, p)
    (ROOT / "residual_pilot.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out.items():
        print(k, " ".join(f"{a}={b:.4f}" for a, b in v.items() if np.isscalar(b)))


if __name__ == "__main__":
    main()
