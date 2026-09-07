"""Deterministic candidate list, cumulative budgets and promotion rules."""

import json

import numpy as np
from common import ROOT

base = {
    "n": 20,
    "rep": "dense",
    "arch": "local",
    "width": 24,
    "kernel": 3,
    "depth": 3,
    "dilate": True,
    "drop": 0.0,
    "act": "gelu",
    "norm": "std",
    "init": "zero",
    "modes": 12,
    "loss": "relative",
    "lr": 0.003,
    "decay": 0.01,
    "batch": 32,
    "clip": 1.0,
    "opt": "adamw",
}


def design():
    trials = [dict(base, rep=r) for r in ("grid", "dense", "moment", "cell")]
    trials += [
        dict(base, arch=a) for a in ("spectral", "multi", "stencil", "attention")
    ]
    trials += [dict(base, loss=s) for s in ("mse", "spectrum", "derivative", "peak")]
    rng = np.random.default_rng(500599)
    space = {
        "rep": ["dense", "moment", "cell"],
        "arch": ["spectral", "local", "multi", "stencil", "attention"],
        "width": [16, 32, 48],
        "kernel": [3, 5],
        "depth": [2, 3, 4],
        "dilate": [True, False],
        "drop": [0.0, 0.03],
        "act": ["gelu", "silu"],
        "norm": ["rms", "std"],
        "init": ["zero", "default"],
        "modes": [8, 16, 24],
        "loss": ["relative", "spectrum", "derivative", "mse"],
        "lr": [0.001, 0.002, 0.004],
        "decay": [0.0, 0.01, 0.04],
        "batch": [16, 32],
        "clip": [0.5, 1.0, 3.0],
        "opt": ["adam", "adamw"],
    }
    for _ in range(12):
        trials.append(
            dict(base, **{k: v[int(rng.integers(len(v)))] for k, v in space.items()})
        )
    return {
        "version": 1,
        "seed": 11,
        "validation": 128,
        "train": 512,
        "stages": [[24, 160], [8, 480], [3, 1200]],
        "checkpoint": 40,
        "screen": trials,
        # Predeclared reranking on the same development subset. Lockbox splits remain untouched.
        "curve": [256, 512, 1024, 2048, 4096, 8192],
        "curve_steps": 1200,
        "random_curve": [512, 2048],
        "replications": [29, 67],
        "numerical": [25, 30, 32, 16],
        "numerical_steps": 800,
        "numerical_count": 1024,
        "selection": "mean aggregate relative norm on first 128 validation cases; report other fidelity endpoints",
    }


if __name__ == "__main__":
    q = ROOT / "TRAINING_QUEUE.json"
    v = design()
    if q.exists():
        assert json.loads(q.read_text()) == v
    else:
        q.write_text(json.dumps(v, indent=1) + "\n")
    print(len(v["screen"]))
