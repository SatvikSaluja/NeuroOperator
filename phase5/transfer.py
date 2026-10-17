"""Can supervised waveform correction add to a controller fitted under a work budget?"""

import sys, time, json
import numpy as np
from common import LOG, ROOT, atomic, lock, log, path
from adaptive import integrate
from adapt_data import file
from hybrid import guard
from plan import load

policies = json.loads((ROOT / "cable/policies.json").read_text())


def compute(p, m, v="base", e=None):
    t = time.monotonic()
    z = integrate(p, v=v, e=e, **policies[m], lib="swift")
    z["seconds"] = time.monotonic() - t
    for k in ["cell", "volt", "dense"]:
        z[k] = z[k].astype("f")
    return z


def simulate():
    plan = load()
    stop = time.monotonic() + 1250
    jobs = [
        (m, s, l, r)
        for s, l, r in [
            ("val", 0, 128),
            ("train", 0, 512),
            ("train", 512, 2048),
            ("val", 128, 256),
        ]
        for m in ["p54", "p57"]
    ]
    assert sum(r - l for _, s, l, r in jobs) == 4608
    atomic(LOG / "transfer_jobs.json", jobs)
    for m, s, l, r in jobs:
        for i in range(l, r):
            if i % 32 == 0:
                guard(stop)
                atomic(LOG / "transfer.json", dict(mode=m, split=s, index=i))
            target = file(s, i, m)
            if target.is_file():
                continue
            result = compute(np.array(plan["schedules"][s][i]), m)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, **result, config=json.dumps(policies[m]))
            temp.replace(target)
        print(m, s, r, flush=True)
        log("validation_policy_data", mode=m, split=s, begin=l, end=r)
    atomic(LOG / "transfer.json", dict(complete=True, count=4608))


def fit():
    from adapt_train import dataset, ready, ridge
    from cell_search import train
    from precision import candidate

    stop = time.monotonic() + 2300
    queue = [(m, 512, 1200, 11) for m in ["p54", "p57"]] + [
        (m, 2048, 3200, seed) for seed in [11, 29, 67] for m in ["p54", "p57"]
    ]
    atomic(LOG / "transfer_train_plan.json", queue)
    for m, c, steps, seed in queue:
        while not ready(m, c):
            guard(stop)
            time.sleep(10)
        assert policies[m]["maximum"] == 8
        ridge(m, c)
        cfg = candidate(
            5,
            c,
            steps,
            "adaptive-" + m + "-full",
            seed,
            numerical=m,
            residual=0.04 if m == "p54" else 0.12,
            lr=0.002,
            mode="full",
        )
        train(cfg, stop, lambda n, c: (dataset(m, "train", c), dataset(m, "val", 128)))


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        with lock("aux"):
            simulate()
    elif sys.argv[1] == "fit":
        with lock("neural"):
            fit()
    else:
        raise ValueError("choose simulate or fit")
