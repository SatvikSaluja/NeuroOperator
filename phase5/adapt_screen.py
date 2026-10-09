"""Controlled resolution, threshold, step-transition and basket ablations."""

import csv
import time
import numpy as np
from common import LOG, path, atomic, lock, log
from adaptive import integrate
from hybrid import guard


def configs():
    grid = {
        "reference": dict(maximum=1),
        "fixed2": dict(maximum=2, fixed=True, baskets=False),
        "fixed4": dict(maximum=4, fixed=True, baskets=False),
        "fixed2basket": dict(maximum=2, fixed=True),
        "fixed4basket": dict(maximum=4, fixed=True),
        "nostagger": dict(maximum=4, stagger=False),
        "alladaptive": dict(maximum=4, baskets=False),
    }
    for k in [2, 4, 8]:
        for name, lo, hi, v in [
            ("tight", 0.2, 1.0, -55.0),
            ("mid", 1.0, 6.0, -44.0),
            ("loose", 5.0, 30.0, -30.0),
            ("rapid", 15.0, 120.0, 0.0),
        ]:
            grid[name + str(k)] = dict(maximum=k, slow=lo, fast=hi, potential=v)
    return grid


def test(z, cfg):
    tic = time.monotonic()
    r = integrate(z["p"], **cfg)
    runtime = time.monotonic() - tic
    a = r["y"]
    b = z["y"]

    def rel(q, y):
        return np.linalg.norm(q - y) / np.linalg.norm(y)

    c = r["steps"]
    cost = c.sum(1) / 3200
    weights = np.array([1] * 3 + [27] * 9 + [1] * 3 + [50] * 9)
    # Count segment advances and not merely soma updates.
    assert weights.sum() == 699
    ng = z["gids"]
    miss = 0
    shifts = []
    for j in range(24):
        pred = r["spikes"][j, : r["counts"][j]] / 40
        true = z["times"][ng == j]
        miss += abs(len(true) - len(pred))
        common = min(len(true), len(pred))
        shifts.extend(abs(true[:common] - pred[:common]))
    return dict(
        rel=rel(a.sum(0), b.sum(0)),
        L2=rel(a[0], b[0]),
        L5=rel(a[1], b[1]),
        sec=runtime,
        cost=cost @ weights / weights.sum(),
        maxshift=max(shifts, default=0.0),
        miscount=miss,
        changes=sum(t > 1.0e-6 for t in shifts),
        peak=abs(np.argmax(abs(a.sum(0))) - np.argmax(abs(b.sum(0)))),
    )


def main():
    table = LOG / "adaptive.csv"
    grid = configs()
    atomic(LOG / "adaptive_settings.json", grid)
    rows = []
    if table.exists():
        with table.open() as f:
            rows = list(csv.DictReader(f))
    completed = {(a["name"], int(a["i"])) for a in rows}
    start = time.monotonic()
    end = start + 1530
    for i in range(128):
        guard(end)
        with np.load(path("val", i, 40)) as f:
            z = {k: f[k] for k in ("p", "y", "gids", "times")}
        for j in np.roll(list(grid), i):
            if (j, i) in completed:
                continue
            row = dict(i=i, name=j, **test(z, grid[j]))
            rows.append(row)
            with table.open("a") as f:
                w = csv.DictWriter(f, fieldnames=row)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
        if i in [7, 31, 63, 127]:
            print("completed", i + 1, round(time.monotonic() - start, 2))
            summary = {}
            for k in grid:
                subset = [r for r in rows if r["name"] == k and int(r["i"]) <= i]
                summary[k] = {
                    col: np.mean([float(r[col]) for r in subset])
                    for col in ["rel", "sec", "cost", "miscount", "changes", "peak"]
                }
                print(k, *np.round(list(summary[k].values()), 6))
            atomic(LOG / "adaptive_summary.json", dict(cases=i + 1, scores=summary))
            log("adaptive_check", cases=i + 1, total=len(grid) * (i + 1))


if __name__ == "__main__":
    with lock("solver2"):
        main()
