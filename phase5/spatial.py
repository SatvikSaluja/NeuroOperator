"""Spatial discretization and event-grid controls on development cases only."""

import csv
import time
from unittest.mock import patch

import numpy as np
import solver
from common import LOG, ROOT, STORE, lock, log, path, resources
from plan import load

original = solver.network


# Each row is an odd spatial mesh of the same lengths and section graph.
def remesh(net, kind):
    for key, meta in net.cell_types.items():
        for name, sec in meta["cell_object"].sections.items():
            old = sec.nseg
            if old == 1:
                continue
            layer = key[:2]
            if kind.startswith("only"):
                if kind != "only-" + layer + "-" + name:
                    continue
                d = old - 2
            elif kind == "minor":
                d = max(3, old - 2)
            elif kind == "half":
                d = max(1, (old // 2) | 1)
            elif kind == "all1":
                d = 1
            elif kind == "L2half":
                d = max(1, (old // 2) | 1) if layer == "L2" else old
            elif kind == "L5half":
                d = max(1, (old // 2) | 1) if layer == "L5" else old
            elif kind == "nobasal":
                d = 1 if "basal" in name else old
            elif kind == "cap5":
                d = min(old, 5)
            elif kind == "trim":
                d = (
                    max(3, old - 2)
                    if layer == "L2"
                    else max(3, old - 2)
                    if old >= 9
                    else old
                )
            else:
                raise ValueError(kind)
            if d == old:
                continue
            sec.nseg = d
            for mech in sec.mechs.values():
                for attr, val in mech.items():
                    if not isinstance(val, list):
                        continue
                    assert attr == "gbar_ar"
                    x, a = map(np.array, val)
                    centers = (np.arange(d) + 0.5) / d
                    coef = np.polyfit(x, np.log(a), 1)
                    assert np.allclose(np.exp(np.polyval(coef, x)), a, atol=1.0e-15)
                    mech[attr] = [
                        list(centers),
                        list(np.exp(np.polyval(coef, centers))),
                    ]
    return net


def evaluate(kind, n, p):
    def factory(*args):
        return remesh(original(*args), kind)

    with patch.object(solver, "network", factory):
        return solver.solve(p, n)


def main():
    p = load()["schedules"]["train"]
    base = STORE / "mesh"
    base.mkdir(exist_ok=True)
    plans = ["minor", "trim", "cap5", "half", "all1", "L2half", "L5half", "nobasal"]
    for k, v in original(*p[0]).cell_types.items():
        for name, sec in v["cell_object"].sections.items():
            if sec.nseg > 1:
                plans.append("only-" + k[:2] + "-" + name)
    t = time.monotonic()
    rows = []
    for i in range(12):
        y = np.load(path("train", i, 40))["y"]
        for k in np.roll(plans, i):
            f = base / f"{k}-{i}.npz"
            if not f.exists():
                if (
                    not resources()["workers"]
                    or (ROOT / "STOP").exists()
                    or time.monotonic() - t > 600
                ):
                    return
                result = evaluate(k, 40, p[i])
                with f.with_suffix(".tmp").open("wb") as h:
                    np.savez_compressed(h, **result)
                f.with_suffix(".tmp").replace(f)
            d = np.load(f)
            q = d["y"]
            e = np.linalg.norm((q - y).sum(0)) / np.linalg.norm(y.sum(0))
            rows.append(
                {
                    "mesh": k,
                    "case": i,
                    "seconds": float(d["seconds"]),
                    "rel": e,
                    "upper": np.linalg.norm(q[0] - y[0]) / np.linalg.norm(y[0]),
                    "deep": np.linalg.norm(q[1] - y[1]) / np.linalg.norm(y[1]),
                }
            )
            d.close()
        with (LOG / "mesh.csv").open("w") as out:
            w = csv.DictWriter(out, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        if i in (0, 3, 11):
            print("N", i + 1, flush=True)
            for k in plans:
                vals = np.mean(
                    [
                        [r["seconds"], r["rel"], r["upper"], r["deep"]]
                        for r in rows
                        if r["mesh"] == k
                    ],
                    0,
                )
                print(k, *np.round(vals, 5), flush=True)
    log("mesh_done", count=len(rows))


if __name__ == "__main__":
    with lock("aux"):
        main()
