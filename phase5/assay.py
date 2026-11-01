"""Run predictions under a locked protocol. This module never opens fine outcomes."""

import sys
import time
import numpy as np
from common import path
from protocol import locked, catalogue, STEPS
from cases import GRID, SIZE, SMALL, locations, dest, persist, ready, vector
from runner import run_jobs
from solver_inputs import external

INVERSE = [
    "C20",
    "linear",
    "P3",
    "P4",
    "P2nom",
    "P2event",
    "P2hybrid",
    "C20cell",
    "D20",
    "D20net",
    "D20shift",
    "F20",
    "F20net",
    "D20small",
    "gainloss",
    "paired",
    "mid8",
    "mid8net",
    "p54",
    "p54net",
    "reference",
]
LOCAL = [
    "F20",
    "F20net",
    "C20",
    "P4",
    "D20",
    "D20net",
    "mid8",
    "mid8net",
    "p54",
    "p54net",
    "reference",
]


def spike_info(z, origin):
    if origin in STEPS:
        ts = z["times"]
        gids = z["gids"]
        rows = [ts[gids == g] for g in range(24)]
        counts = np.array([len(r) for r in rows])
        a = np.zeros((24, 64))
        for g, r in enumerate(rows):
            a[g, : len(r)] = r
    else:
        counts = z["counts"]
        a = z["emission"] if "emission" in z else z["spikes"] / 40
    return a, counts


def evaluate(table, params, variant, source_data, diagnostics, accelerated=False):
    from predict5 import predict, chemistry

    predictions = {}
    wall = {}
    for name in sorted({q["source"] for q in table.values()}):
        start = time.monotonic()
        if name in source_data:
            z = source_data[name]
        elif name == "prior":
            z = [dict(p=p, events=external(p, variant)) for p in params]
        else:
            # For a repeated-gain bank all candidates have the same drive.
            common_e = external(params[0], variant) if len(params) == 64 else None
            if common_e is not None:
                assert np.all(params[:, 2:] == params[0, 2:])
            method = "D20swift" if name == "D20" and accelerated else name
            z = [chemistry(p, method, variant, e=common_e) for p in params]
        wall[name] = time.monotonic() - start
        for idx, r in enumerate(z):
            assert np.array_equal(r["p"], params[idx]), (idx, name)
            np.testing.assert_array_equal(r["events"], external(params[idx], variant))
        if diagnostics and name != "prior":
            t, c = zip(*(spike_info(r, name) for r in z))
            predictions["spike_" + name] = np.array(t)
            predictions["count_" + name] = np.array(c, dtype="i2")
            from risk import RISK, risk_score

            if name in RISK:
                predictions["risk_" + name] = risk_score(name, z)
            if "steps" in z[0]:
                predictions["work_" + name] = np.stack([r["steps"] for r in z])
        for label, method in table.items():
            if method["source"] != name:
                continue
            start = time.monotonic()
            ens = predict(method, z)
            assert ens.shape[1:] == (len(params), 2, 80) and np.isfinite(ens).all(), (
                label
            )
            wall["post_" + label] = time.monotonic() - start
            # Preserve every member. Reductions in analysis use double precision.
            predictions[label] = ens
    return predictions, wall


def assay(job):
    s, i, v = job
    methods = catalogue()
    if v == "bank":
        methods = {a: methods[a] for a in INVERSE}
        p = np.tile(vector(s, i), (len(GRID), 1))
        p[:, :2] = GRID
    else:
        p = np.stack([vector(s, j, v) for j in range(i, i + SIZE)])
        if v in SMALL:
            methods = {a: methods[a] for a in LOCAL}
    source_data = {}
    if v not in SMALL and v != "bank":
        for name in STEPS:
            n = int(name[1:])
            assert n < 40
            source_data[name] = []
            for j in range(i, i + SIZE):
                with np.load(path(s, j, n, v)) as z:
                    source_data[name].append(dict(z))
    predictions, wall = evaluate(
        methods,
        p,
        "base" if v == "bank" or v in SMALL else v,
        source_data,
        v != "bank" and v not in SMALL,
        accelerated=v == "bank" or v in SMALL,
    )
    predictions.update(
        p=p,
        models=np.array(list(methods)),
        runtime_names=np.array(list(wall)),
        runtimes=np.array(list(wall.values())),
    )
    persist(dest(job), predictions)


if __name__ == "__main__":
    arm = sys.argv[1]
    locked()
    jobs = locations(arm)
    run_jobs(
        arm, jobs, assay, ready, maxworkers=int(sys.argv[2]) if len(sys.argv) > 2 else 4
    )
