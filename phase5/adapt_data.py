"""Paired numerical controls at four cost levels. No evaluation splits."""

import json
import time
import numpy as np
from adapt_screen import configs
from adaptive import integrate
from common import LOG, STORE, lock, atomic, log
from hybrid import guard
from plan import load

cache = STORE.parent / "adaptive_v1"
modes = ["mid8", "loose4", "tight8", "rapid4"]


def file(s, i, method):
    return cache / method / s / f"{i:05}.npz"


def compute(p, method, v="base", e=None):
    start = time.perf_counter()
    z = integrate(p, v=v, e=e, **configs()[method])
    z["seconds"] = time.perf_counter() - start
    for k in ("cell", "volt", "dense"):
        z[k] = z[k].astype("f")
    return z


def main():
    tasks = []
    for m in modes:
        tasks.append((m, "val", 0, 128))
        tasks.append((m, "train", 0, 512))
    for m in modes:
        tasks.append((m, "train", 512, 2048 if m != "tight8" else 1024))
    for m in modes:
        tasks.append((m, "val", 128, 256))
    tasks.append(("mid8", "train", 2048, 4096))
    total = sum(r - l for _, _, l, r in tasks)
    assert total <= 11000
    atomic(
        LOG / "adaptive_jobs.json",
        dict(jobs=tasks, total=total, configs={m: configs()[m] for m in modes}),
    )
    plan = load()
    count = 0
    stop = time.monotonic() + 2600
    for j, (m, s, l, r) in enumerate(tasks):
        for i in range(l, r):
            if i % 32 == 0:
                guard(stop)
                atomic(
                    LOG / "adaptive_data.json",
                    dict(
                        total=total,
                        completed=count,
                        block=j,
                        method=m,
                        split=s,
                        index=i,
                    ),
                )
            target = file(s, i, m)
            if not target.is_file():
                z = compute(np.array(plan["schedules"][s][i]), m)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **z, config=json.dumps(configs()[m]))
                tmp.replace(target)
            count += 1
        log("adaptive_data", method=m, split=s, begin=l, end=r, completed=count)
        print(m, s, r, count, flush=True)
    atomic(
        LOG / "adaptive_data.json", dict(total=total, completed=count, complete=True)
    )


if __name__ == "__main__":
    with lock("solver2"):
        main()
