import json
from pathlib import Path

import numpy as np

base = Path("phase3")


def settings(k):
    if k == "new":
        u = np.random.default_rng(314159).random((64, 4))
        return np.c_[
            0.6 + 0.8 * u[:, :2],
            22 + 8 * u[:, 2],
            47 + 10 * u[:, 3],
            700000000 + 4096 * np.arange(64),
            np.zeros(64),
        ]
    if k == "fit":
        return np.array(
            [
                list(p)
                for label, i, *p in json.loads(Path("data/manifest.json").read_text())
                if label == "train"
            ]
            + [
                p
                for label, i, p, s in json.loads(Path("phase2/train.json").read_text())
                if label == "grow"
            ]
        )
    if k == "val":
        return np.array(
            [
                p
                for label, i, *p in json.loads(Path("data/manifest.json").read_text())
                if label == "val"
            ]
        )


def sources(k):
    if k == "fit":
        return [Path(f"data/train_{i}.npz") for i in range(256)] + [
            Path(f"phase2/sim/grow_{i}.npz") for i in range(768)
        ]
    if k == "val":
        return [Path(f"data/val_{i}.npz") for i in range(40)]
    return [base / f"data/{k}_{i}.npz" for i in range(256 if k == "lowfit" else 64)]


def traces(k, n=None):
    return np.array([np.load(f)["y"][:, :320:4] for f in sources(k)[:n]])
