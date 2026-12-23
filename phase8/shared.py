import csv, sys, time

sys.path[:0] = ["phase6", "phase7"]
from common import np, torch, C, seeds, spikes, metrics, features, Net, save, R, mean
from pathlib import Path
from torch import nn
from base import guard

P = Path("phase8")


def check():
    guard()
    if (P / "STOP").exists():
        raise SystemExit("STOP")
    for f in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(f.read_text()) < 35
            and (f.parent / "status").read_text().strip() == "Discharging"
        ):
            raise SystemExit("battery")


def write(name, rows):
    path = P / (name + ".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def stack(prefix, n, folder=C):
    ds = [dict(np.load(folder / (prefix + str(i) + ".npz"))) for i in range(n)]
    return {k: np.stack([r[k] for r in ds]) for k in ds[0]}


def ci(v):
    v = np.array(v)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, np.nan
    return (
        v.mean(),
        *np.percentile(
            np.random.default_rng(803).choice(v, (2000, len(v))).mean(1), [2.5, 97.5]
        ),
    )


def err(a, y):
    return np.sqrt(((a - y) ** 2).mean(-1))


def score(a, y):
    v = metrics(a, y)
    return {k: v[k] for k in ("mV", "relative", "F1", "countMAE")}


def summary(method, a, y, ref=None):
    v = [score(q, y) for q in a]
    delta = err(a, y) - (0 if ref is None else err(ref, y))
    d, l, h = ci(delta.mean(0).reshape(len(y), -1).mean(1))
    return dict(method=method, **mean(v), effect=d, low=l, high=h)
