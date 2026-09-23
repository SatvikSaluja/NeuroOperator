"""Fit low-dimensional temporal discretization coefficients by progressive screening."""

import json
import time

import numpy as np
from common import LOG, ROOT, atomic, lock, log, path, resources
from engine import run
from plan import load
from scipy.stats import qmc


def search(n, deadline):
    plan = load()
    p = plan["schedules"]["train"][:48]
    ref = np.stack([np.load(path("train", i, 40))["y"] for i in range(len(p))])
    # Match the leading artificial damping coefficient (theta-1/2)*dt.
    theta = 0.5 + 0.5 * n / 40
    choices = [
        [1, 0, 0],
        [theta, 0, 0],
        [theta, 1 - theta, 1 - theta],
        [theta, 0, 1 - theta],
        [1, 0, 1 - theta],
        [1, 1 - theta, 0],
    ]
    points = qmc.Sobol(3, scramble=True, seed=525).random_base2(6)
    choices.extend((points * [0.49, 0.45, 0.55] + [0.55, -0.08, -0.1]).tolist())
    out = LOG / f"closure-{n}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    ids = list(range(len(choices)))
    for cases, keep in [(4, 16), (16, 5), (48, 1)]:
        for j in ids:
            item = results.setdefault(str(j), {"values": choices[j], "errors": []})
            assert item["values"] == choices[j]
            if len(item["errors"]) >= cases:
                continue
            if (
                time.monotonic() > deadline
                or not resources()["workers"]
                or (ROOT / "STOP").exists()
            ):
                return
            for i in range(len(item["errors"]), cases):
                pred = run(p[i], n, method="bubble", density=4, correct=choices[j])["y"]
                y = ref[i]
                err = np.linalg.norm((pred - y).sum(0)) / np.linalg.norm(y.sum(0))
                assert np.isfinite(err)
                item["errors"].append(err)
            atomic(out, results)
        ids = sorted(ids, key=lambda k: np.mean(results[str(k)]["errors"][:cases]))[
            :keep
        ]
        print(
            "screen",
            n,
            cases,
            keep,
            ids[0],
            round(np.mean(results[str(ids[0])]["errors"][:cases]), 5),
            flush=True,
        )
    best = choices[ids[0]]
    summary = {
        "n": n,
        "winner": ids[0],
        "coefficients": best,
        "training_evals": sum(len(x["errors"]) for x in results.values()),
    }
    atomic(LOG / f"closure-{n}-best.json", summary)
    log("closure", **summary)


if __name__ == "__main__":
    with lock("aux"):
        stop = time.monotonic() + 720
        for n in [20, 16, 30]:
            search(n, stop)
