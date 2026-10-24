"""Frozen observations, grid, perturbations and file conventions. No torch or NEURON import."""

import json
from functools import lru_cache
import numpy as np
from common import STORE, ROOT
from plan import load, parameters
from protocol import ARCHIVE, CONTRASTS, SETS, sha

BASE = STORE.parent / "evaluation_v1"
SIZE = 8
GRID = np.array(
    [[a, b] for a in np.arange(8) * 0.1 + 0.65 for b in np.arange(8) * 0.1 + 0.65]
)
ORDER = np.random.default_rng(208441).integers(0, len(GRID), size=64)
SMALL = []
for mag in [0.01, 0.0025]:
    for i, u in enumerate(["a", "b"]):
        for sign in [1, -1]:
            v = np.zeros(2)
            v[i] = mag * sign
            SMALL.append((f"{u}{sign * mag:+g}", v))
for i, x in enumerate([[1, 1], [1, -1], [-1, 1], [-1, -1]]):
    SMALL.append(("cross" + str(i), 0.04 * np.array(x)))
SMALL = dict(SMALL)


@lru_cache(maxsize=1)
def schedules():
    return load()


@lru_cache(maxsize=1)
def signature():
    return sha(ARCHIVE / "freeze.json")


def vector(s, i, v="base"):
    if v in SMALL:
        p = parameters(schedules(), (s, i, 40, "base"))
        p[:2] += SMALL[v]
        return p
    if v == "support":
        p = parameters(schedules(), (s, i, 40, "base"))
        p[:2] = GRID[ORDER[i]]
        return p
    return parameters(schedules(), (s, i, 40, v))


def locations(arm):
    if arm == "confirm":
        return [("val", i, "base") for i in range(128, 256, SIZE)]
    if arm == "full":
        return [(s, i, "base") for s, n in SETS.items() for i in range(0, n, SIZE)] + [
            ("final", i, v) for v in CONTRASTS for i in range(0, 64, SIZE)
        ]
    if arm == "perturb":
        return [("final", i, v) for v in SMALL for i in range(0, 32, SIZE)]
    if arm == "inverse":
        return [("final", i, "bank") for i in range(64)]
    raise ValueError(arm)


def dest(job):
    s, i, v = job
    return BASE / s / f"{i:04}-{v}.npz"


def target(i, v):
    return BASE / "hnn" / f"{i:04}-{v}.npz"


def persist(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data, lock=signature())
    tmp.replace(path)


def ready(job):
    p = dest(job)
    if not p.exists():
        return False
    with np.load(p) as r:
        assert str(r["lock"]) == signature(), p
    return True
