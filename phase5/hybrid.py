"""In-solver approximations. All variants use identical event reconstructions."""

import csv
import json
import os
import time

import numpy as np
from common import LOG, ROOT, STORE, lock, log, path, resources
from engine import run
from plan import load, parameters

CAP2 = json.loads((ROOT / "REDUCED_BUDGET.json").read_text())
CACHE = STORE.parent / "hybrid_v1"
CACHE.mkdir(parents=True, exist_ok=True)


def rule(n, mode):
    theta = 0.5 + n / 80
    config = {
        "n": n,
        "kind": "full",
        "method": "bubble",
        "density": 4,
        "delivery": 0,
        "correct": [1.0, 0.0, 0.0],
    }
    if mode == "tuned":
        config["correct"] = json.loads((LOG / f"closure-{n}-best.json").read_text())[
            "coefficients"
        ]
    elif mode == "theta":
        config["correct"] = [theta, 0.0, 0.0]
    elif mode == "match" or mode.startswith("deliver"):
        config["correct"] = [theta, 0.0, 1.0 - theta]
        if mode.startswith("deliver"):
            config["delivery"] = int(mode[-1])
    elif mode == "raw":
        pass
    elif mode.startswith("mesh-"):
        config["kind"] = mode[5:]
    else:
        raise ValueError(mode)
    return config


def record(split, i, n, mode, v="base"):
    return CACHE / f"{n}-{mode}" / split / f"{i:05d}-{v}.npz"


def numerical(p, cfg, v):
    from solver_inputs import external

    e = external(p, v)
    start = time.monotonic()
    q = run(p, e=e, variant=v, **cfg)
    runtime = time.monotonic() - start
    n = cfg["n"]
    step = n // 5 if n % 5 == 0 else n // 4
    times = []
    gids = []
    for g, r in enumerate(q["counts"]):
        times.extend(q["spikes"][g, :r] / n + 1.0e-10)
        gids.extend([g] * r)
    ix = np.flatnonzero(e >= 0)
    times.extend(e[ix])
    gids.extend(ix + 24)
    assert np.isfinite(q["native"]).all() and np.isfinite(q["volt"]).all()
    return {
        "p": np.asarray(p),
        "n": n,
        "events": e,
        "variant": v,
        "gids": np.array(gids, "i2"),
        "times": np.array(times),
        "seconds": runtime,
        "y": q["y"],
        "native": q["native"].astype("f"),
        "cell": q["cell"][:, :, ::step].astype("f"),
        "volt": q["volt"][:, ::step].astype("f"),
    }


def generate(plan, s, i, n, mode, v="base"):
    if s not in ("train", "val", "random"):
        raise ValueError("unsealed development splits only")
    target = record(s, i, n, mode, v)
    if target.exists():
        return False
    p = parameters(plan, (s, i, n, v))
    cfg = rule(n, mode)
    result = numerical(p, cfg, v)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **result, config=json.dumps(cfg))
    tmp.replace(target)
    return True


def guard(stop):
    if (
        time.monotonic() > stop
        or not resources()["workers"]
        or (ROOT / "STOP").exists()
    ):
        raise SystemExit("paused")


def sweep():
    plan = load()
    variants = []
    for n in CAP2["grid_screen"]["n"]:
        choices = ["raw", "theta", "match"]
        if n in (16, 20, 30):
            choices += ["tuned"]
        if n == 20:
            choices += ["deliver1", "deliver2", "deliver3"]
        for c in choices:
            variants.append((n, c))
    out = LOG / "grid.csv"
    results = []
    stop = time.monotonic() + 1700
    counter = 0
    for i in range(128):
        guard(stop)
        y = np.load(path("val", i, 40))["y"]
        for j in np.roll(np.arange(len(variants)), i):
            n, mode = variants[j]
            counter += generate(plan, "val", i, n, mode)
            with np.load(record("val", i, n, mode)) as z:
                a = z["y"]
                b = a.sum(0)
                d = y.sum(0)
                err = lambda r, t: np.linalg.norm(r - t) / np.linalg.norm(t)
                power = lambda r: np.sum(abs(np.fft.rfft(r)[1:]) ** 2)
                results.append(
                    {
                        "n": n,
                        "mode": mode,
                        "i": i,
                        "sec": float(z["seconds"]),
                        "rel": err(b, d),
                        "upper": err(a[0], y[0]),
                        "deep": err(a[1], y[1]),
                        "latency": abs(np.argmax(abs(b)) - np.argmax(abs(d))),
                        "power": abs(power(b) / power(d) - 1),
                    }
                )
        if i in (7, 15, 31, 63, 127):
            with out.with_suffix(".tmp").open("w") as f:
                w = csv.DictWriter(f, fieldnames=results[0])
                w.writeheader()
                w.writerows(results)
            out.with_suffix(".tmp").replace(out)
            print("cases", i + 1, flush=True)
            for n, c in variants:
                r = np.array(
                    [
                        [a[k] for k in ("rel", "upper", "deep", "power", "sec")]
                        for a in results
                        if a["n"] == n and a["mode"] == c
                    ]
                )
                print(n, c, *np.round(r.mean(0), 6), flush=True)
            log("grid_screen", cases=i + 1, new=counter)


if __name__ == "__main__":
    os.nice(4)
    with lock("aux"):
        sweep()
