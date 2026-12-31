from pathlib import Path
import numpy as np, sys, pandas as pd, json, os, time

sys.path.insert(0, "phase18")
from common18 import cells, save, write, guard as old_guard, spikes, C as old
from scoring import stats, match

P = Path("phase19")
C = P / "cache"
C.mkdir(exist_ok=True)


def guard():
    old_guard()
    if (P / "STOP").exists():
        raise SystemExit(75)


H = [128, 256, 512, 1024, 2016, 2048]


def data():
    for g in ["phase15", "phase16", "fresh", "shift", "historical"]:
        for r, z in cells(g):
            guard()
            yield dict(r, group=g, kind=r.get("stratum", "5_spiny")), z


def ci(x):
    x = np.array(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    return np.quantile(
        np.random.default_rng(19001).choice(x, (10000, len(x))).mean(1), [0.025, 0.975]
    )


def division(a, b):
    return a / b if b else np.nan
