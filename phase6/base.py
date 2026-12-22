import json
import os
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
cfg = json.loads(
    Path(sys.argv[1] if len(sys.argv) > 1 else root / "config.json").read_text()
)
run = root / cfg["id"]
run.mkdir(exist_ok=True)
data = run / "data"
data.mkdir(exist_ok=True)


def save(p, fn):
    t = p.with_suffix(".pending")
    with t.open("wb") as f:
        fn(f)
    t.replace(p)


def log(event, **values):
    with (run / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=time.time(), event=event, **values)) + "\n")


def guard():
    if time.time() > float(os.getenv("END_TIME", "inf")) or (root / "STOP").exists():
        raise RuntimeError("budget or STOP")


T = cfg["samples"]
dt = cfg["bin"]
D = cfg["delay_bins"]


def kernel(events):
    t = np.arange(T) * dt
    peak = np.log(10) / 1.8
    k = (np.exp(-t / 5) - np.exp(-t / 0.5)) / (np.exp(-peak / 5) - np.exp(-peak / 0.5))
    return np.convolve(events, k)[:T]


def stimulus(s, i, cell):
    r = np.random.default_rng([cfg["seed"], list(cfg["splits"]).index(s), i, cell])
    kind = i % 4
    # Separate draws of continuous cell parameters. Novel profiles outside fitting range.
    p = r.uniform(0.85, 1.15, 4)
    if s == "novel":
        p[2 + i % 2] = r.choice([0.75, 1.25])
    if s in ("sensitivity", "bank"):
        kind = 3
    a, b = (int(r.integers(8, 20)), int(r.integers(T - 24, T - 6)))
    x = np.zeros((3, T))
    amp = r.uniform(0.04, 1.0) * [1.6, 0.72][cell % 2]
    x[0, a:b] = amp
    if kind == 1:
        x[0, a:b] *= np.linspace(0, 1, b - a)
    if kind == 2:
        x[0, a:b] += r.normal(0, 0.35 * (1.6 if cell % 2 == 0 else 0.72), b - a)
    if kind == 3 or s == "pair":
        x[0] *= 0.5
        for j, count in [(1, 7), (2, 5)]:
            idx = r.choice(np.arange(a, b), count, replace=False)
            x[j, idx] = r.uniform(0.002, 0.012, count) * (1 if j == 1 else 2)
    return x, p, kind


def path(s, i):
    return data / f"{s}-{i:04}.npz"


def load(s):
    files = []
    for i in range(cfg["splits"]["train" if s == "deriv" else s]):
        with np.load(path(s, i)) as z:
            files.append(dict(z))
    return {k: np.stack([v[k] for v in files]) for k in files[0]}
