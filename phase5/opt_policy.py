"""Screen per-cell time-step controllers by training error under multiple work budgets."""

import time
import csv
import numpy as np
from scipy.stats import qmc
from common import LOG, path, log, lock, atomic
from adaptive import integrate
from adapt_screen import configs, test
from hybrid import guard

bands = [0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.67]


def proposals():
    cfg = [
        dict(maximum=8, slow=a, fast=b, potential=v)
        for a, b in [(0.2, 1.0), (1.0, 6.0), (5.0, 30.0), (15.0, 120.0)]
        for v in [-55.0, -44.0, 90.0]
    ]
    for u in qmc.Sobol(4, scramble=True, seed=5021).random_base2(6):
        lo = 10.0 ** (-1.1 + 2.6 * u[0])
        hi = lo * 10.0 ** (0.15 + 1.4 * u[1])
        cfg.append(
            dict(
                maximum=4 if u[3] < 0.33 else 8,
                slow=lo,
                fast=hi,
                potential=-62.0 + u[2] * 95.0,
            )
        )
    return cfg


def screen():
    stop = time.monotonic() + 1500
    params = proposals()
    atomic(LOG / "policy_candidates.json", params)
    # Slots for each budget force coverage of both fast and conservative policies.
    candidates = list(range(len(params)))
    target = LOG / "policy_curve.csv"
    labels = ["rel", "cost", "sec", "miscount", "changes", "peak"]
    results = {}
    if target.exists():
        with target.open() as f:
            for r in csv.DictReader(f):
                results[(r["split"], int(r["id"]), int(r["i"]))] = [
                    float(r[k]) for k in labels
                ]
    for stage, (split, N, keep) in enumerate(
        [("train", 8, 4), ("train", 32, 2), ("train", 128, 1), ("val", 128, 1)]
    ):
        for idx in range(N):
            i = idx + 6400 if split == "train" else idx
            if idx % 4 == 0:
                guard(stop)
            with np.load(path(split, i, 40)) as f:
                z = {k: f[k] for k in ("y", "p", "gids", "times")}
            for j in np.roll(candidates, i):
                key = (split, int(j), i)
                if key in results:
                    continue
                summary = test(z, dict(params[j], lib="swift"))
                results[key] = [summary[k] for k in labels]
                row = dict(split=split, id=int(j), i=i, **summary)
                with target.open("a") as f:
                    writer = csv.DictWriter(f, fieldnames=row)
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
        scores = {}
        for j in candidates:
            rows = np.array(
                [
                    results[split, j, (6400 if split == "train" else 0) + i]
                    for i in range(N)
                ]
            )
            scores[j] = dict(zip(labels, rows.mean(0)))
        chosen = []
        for bound in bands:
            ok = [j for j in candidates if scores[j]["cost"] <= bound]
            if ok:
                chosen.extend(
                    sorted(ok, key=lambda j: (scores[j]["rel"], scores[j]["cost"]))[
                        :keep
                    ]
                )
        chosen.extend(sorted(candidates, key=lambda j: scores[j]["cost"])[:keep])
        chosen.extend(sorted(candidates, key=lambda j: scores[j]["rel"])[:keep])
        chosen = sorted(set(chosen))
        atomic(
            LOG / f"policy_stage{stage}.json",
            dict(split=split, N=N, scores=scores, chosen=chosen),
        )
        print("stage", stage, len(candidates), "selected", chosen, flush=True)
        if stage == 3:
            for j in sorted(candidates, key=lambda k: scores[k]["cost"]):
                print(j, *np.round([scores[j][k] for k in labels], 7))
        else:
            candidates = chosen
        log(
            "step_policy_search",
            stage=stage,
            split=split,
            cases=N,
            kept=chosen,
            trajectories=len(results),
        )


def verify():
    start = time.monotonic()
    # Compare the improved computational path with baseline on the same anatomy.
    dest = LOG / "swift.csv"
    done = set()
    if dest.exists():
        with dest.open() as f:
            done = {(int(r["i"]), r["name"]) for r in csv.DictReader(f)}
    for i in range(128):
        guard(start + 900)
        p = np.load(path("val", i, 40))["p"]
        for name in ["reference", "tight8", "mid8", "rapid4"]:
            if (i, name) in done:
                continue
            cfg = configs()[name]
            a = integrate(p, **cfg)
            b = integrate(p, **cfg, lib="swift")
            rel = np.linalg.norm(a["y"] - b["y"]) / np.linalg.norm(a["y"])
            row = dict(
                i=i,
                name=name,
                rel=rel,
                vmax=abs(a["volt"] - b["volt"]).max(),
                steps=(a["steps"] != b["steps"]).sum(),
                spikes=(a["spikes"] != b["spikes"]).sum(),
            )
            with dest.open("a") as f:
                w = csv.DictWriter(f, fieldnames=row)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
    with dest.open() as f:
        rows = list(csv.DictReader(f))
    stats = {
        k: max(float(r[k]) for r in rows) for k in ["rel", "vmax", "steps", "spikes"]
    }
    print("max of", len(rows), stats, flush=True)
    assert stats["rel"] < 1.0e-7 and stats["steps"] == 0 and stats["spikes"] == 0


if __name__ == "__main__":
    with lock("aux"):
        verify()
        screen()
