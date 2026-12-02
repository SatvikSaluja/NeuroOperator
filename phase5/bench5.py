"""Warm single-schedule benchmarks. No target, cached events or cached state in solver times."""

import csv
import json
import platform
import resource
import sys
import time

import numpy as np
from cases import signature, vector
from common import LOG, ROOT, atomic, lock, path, resources
from protocol import RESULT, STEPS, locked
from stats5 import limits, read, rel, weights, write

N = 24
CLOCK = time.perf_counter
WORK = LOG / "isolated"
WORK.mkdir(exist_ok=True)
HNN = STEPS + ["C40", "record20"]
SPECIAL = ["direct", "exact", "D20original"]
POST = ("C16", "C20", "C25", "C30", "C32")
RETRY = ("F10", "Fvar", "mid8", "p54")


def stock(method, p):
    from circuit import h, network
    from solver import solve

    if method == "record20":
        return solve(p, 20)["y"]
    n = int(method[1:])
    d = h.simulate_dipole(network(*p), tstop=80.0, dt=1 / n, n_trials=1, verbose=False)[
        0
    ]
    return np.stack([d.data[k][:-1:n] for k in ("L2", "L5")])


def run(stage):
    sig = signature()
    if stage == "stock":
        methods = HNN
    else:
        import torch
        from predict5 import chemistry, predict
        from risk import risk_score
        from solver_inputs import external

        torch.set_num_threads(1)
        table = locked()
        methods = sorted({q["source"] for q in table.values()} - set(POST)) + SPECIAL
    for i in range(-1, N):
        target = WORK / f"{stage}-{i}.json"
        if target.exists():
            assert json.loads(target.read_text())["signature"] == sig
            continue
        assert resources()["workers"] and not (ROOT / "STOP").exists(), "paused"
        p = vector("final", i if i >= 0 else N)
        duration, err, score = {}, {}, {}
        if stage != "stock":
            for key in POST:
                with np.load(path("final", i if i >= 0 else N, int(key[1:]))) as f:
                    z = dict(f)
                for k, q in table.items():
                    if q["source"] != key or q["kind"] == "raw":
                        continue
                    now = CLOCK()
                    a = predict(q, [z]).mean(0, dtype=float)[0]
                    duration[k] = CLOCK() - now
                    score[k] = a
        order = np.random.default_rng(741 + i).permutation(methods)
        for key in order:
            now = CLOCK()
            if stage == "stock":
                a = stock(key, p)
                duration[key] = CLOCK() - now
                n = 20 if key == "record20" else int(key[1:])
                with np.load(path("final", i if i >= 0 else N, n)) as f:
                    err[key] = float(np.max(np.abs(a - f["y"])))
                assert err[key] < 1e-11, (key, err[key])
                continue
            if key == "prior":
                z = {"p": p, "events": external(p, "base")}
            else:
                z = chemistry(
                    p, {"D20": "D20swift", "D20original": "D20"}.get(key, key)
                )
            elapsed = CLOCK() - now
            duration["base_" + key] = elapsed
            if key in SPECIAL:
                duration[key] = elapsed
                score[key] = z["y"]
            for k, q in table.items():
                if ("D20original" if k in ("D20patch","D20linear") else q["source"]) != key:
                    continue
                now = CLOCK()
                a = predict(q, [z]).mean(0, dtype=float)[0]
                duration[k] = elapsed + (CLOCK() - now)
                score[k] = a
            if key in RETRY:
                now = CLOCK()
                risk_score(key, [z])
                duration["risk_" + key] = CLOCK() - now
        body = {
            "index": i,
            "signature": sig,
            "seconds": duration,
            "max_abs": err,
            "prediction": {k: x.tolist() for k, x in score.items()},
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "host": platform.platform(),
            "load1": __import__("os").getloadavg()[0],
        }
        atomic(target, body)
        print(stage, i, round(sum(duration.values()), 3), flush=True)


def summary():
    table = locked()
    _, truth, z, _ = read("final")
    errors = {k: rel(a.mean(0).sum(1), truth.sum(1)).mean() for k, a in z.items()}
    times = {}
    audit = {}
    memory = {}
    warm = []
    for stage in ["stock", "compiled"]:
        data = [
            json.loads((WORK / f"{stage}-{i}.json").read_text()) for i in range(-1, N)
        ]
        assert all(r["signature"] == signature() for r in data)
        memory[stage] = max(q["rss_kib"] for q in data)
        for k, v in data[0]["seconds"].items():
            times[k] = np.array([q["seconds"][k] for q in data[1:]])
            warm.append(
                {
                    "process": stage,
                    "component": k,
                    "first_call_s": v,
                    "mean_s": times[k].mean(),
                }
            )
        for k in data[0]["prediction"]:
            a = np.stack([q["prediction"][k] for q in data[1:]])
            ref = (
                truth[:N]
                if k in ("direct", "exact")
                else z["D20" if k == "D20original" else k].mean(0)[:N]
            )
            audit[k] = float(np.max(np.abs(a - ref)))
            assert audit[k] < 1e-7, (k, audit[k])
            if k in SPECIAL:
                errors[k] = rel(a.sum(1), truth[:N].sum(1)).mean()
        if stage == "stock":
            audit["max_stock_difference"] = max(
                max(r["max_abs"].values()) for r in data
            )
    write("timing_components.csv", warm)
    write(
        "timing_samples.csv",
        [dict(case=i, **{k: x[i] for k, x in times.items()}) for i in range(N)],
    )
    atomic(RESULT / "timing_check.json", {"peak_kib": memory, "max_abs": audit})
    for k, q in table.items():
        base = q["source"]
        if base in POST and k != base:
            times[k] += times["record20" if k in ("C20cell", "C20long") else base]
    errors["C40"] = 0.0
    rows = []
    for k in ["C40"] + sorted(table) + SPECIAL:
        t = times[k]

        def ratio(ref, t=t):
            x = times[ref]
            return (x.mean() / t.mean(), *limits((weights(N) @ x) / (weights(N) @ t)))

        speed, l, h = ratio("C40")
        fast, ll, hh = ratio("reference")
        rows.append(
            {
                "method": k,
                "n_time": N,
                "n_error": N if k in SPECIAL else len(truth),
                "error": errors[k],
                "mean_ms": t.mean() * 1e3,
                "median_ms": np.median(t) * 1e3,
                "stock_speed": speed,
                "low": l,
                "high": h,
                "reference_speed": fast,
                "ref_low": ll,
                "ref_high": hh,
                "direct_speed": times["direct"].mean() / t.mean(),
            }
        )
    for r in rows:
        r["frontier"] = r["n_error"] == len(truth) and not any(
            u["n_error"] == len(truth)
            and u["error"] <= r["error"]
            and u["mean_ms"] < r["mean_ms"]
            for u in rows
        )
    write("timing.csv", rows)
    with open(RESULT / "retries.csv") as f:
        retired = []
        for q in csv.DictReader(f):
            k = q["method"]
            total = (
                times[k].mean()
                + times["risk_" + k].mean()
                + float(q["rate"]) * times["reference"].mean()
            )
            retired.append(
                dict(
                    **q,
                    estimated_ms=total * 1000,
                    stock_speed=times["C40"].mean() / total,
                    reference_speed=times["reference"].mean() / total,
                )
            )
    write("retry_cost.csv", retired)
    for r in rows:
        if r["frontier"] or r["method"] in [
            "D20net",
            "mid8net",
            "p54net",
            "P4",
            "direct",
            "exact",
        ]:
            print(
                r["method"],
                "{:.6g} {:.2f}ms {:.2f}x {:.2f}x".format(
                    r["error"], r["mean_ms"], r["stock_speed"], r["reference_speed"]
                ),
            )


if __name__ == "__main__":
    with lock("timing"):
        mode = sys.argv[1]
        assert mode in ("stock", "compiled", "summary")
        summary() if mode == "summary" else run(mode)
