"""Validation-only selection, then paired training data for temporal error correction."""

import json, time, csv
import numpy as np
from hybrid import generate, lock, LOG, guard, log, CACHE
from common import atomic
from plan import load


def grid_choice():
    target = LOG / "grid_choice.json"
    if target.exists():
        return json.loads(target.read_text())
    with (LOG / "grid.csv").open() as f:
        data = list(csv.DictReader(f))
    choice = {}
    # Smallest loss at each of four predetermined accuracy/time budgets.
    for n in (20, 10, 30, 16):
        names = sorted({r["mode"] for r in data if int(r["n"]) == n})
        scores = {}
        for m in names:
            records = [r for r in data if int(r["n"]) == n and r["mode"] == m]
            assert len(records) == 128 and len({r["i"] for r in records}) == 128
            scores[m] = np.mean([float(r["rel"]) for r in records])
        choice[str(n)] = min(scores, key=scores.get)
    atomic(target, choice)
    return choice


def main():
    plan = load()
    chosen = grid_choice()
    stop = time.monotonic() + 4500
    started = time.monotonic()
    extra = 0
    # Centered gain contrasts plus matching single-schedule corrections.
    tasks = []
    for n in (20, 10, 30, 16):
        tasks.append((n, "train", 0, 512, ["base"]))
    for s, N in [("val", 32), ("train", 128)]:
        tasks.append((20, s, 0, N, ["a+", "a-", "b+", "b-", "swap", "nmda", "gabab"]))
    for n in (20, 10, 16, 30):
        tasks.append((n, "train", 512, 1024, ["base"]))
    for n in (20, 10):
        tasks.append((n, "train", 1024, 2048, ["base"]))
    for n in (20, 10, 16, 30):
        tasks.append((n, "val", 128, 256, ["base"]))
    atomic(LOG / "augment_plan.json", tasks)
    for k, (n, s, l, h, vs) in enumerate(tasks):
        m = chosen[str(n)]
        for i in range(l, h):
            if i % 16 == 0:
                guard(stop)
                atomic(
                    LOG / "augment.json",
                    dict(
                        block=k,
                        total=len(tasks),
                        n=n,
                        mode=m,
                        case=i,
                        new=extra,
                        elapsed=round(time.monotonic() - started, 2),
                    ),
                )
            for v in vs:
                extra += generate(plan, s, i, n, m, v)
        log(
            "grid_training_data",
            block=k,
            n=n,
            split=s,
            mode=m,
            begin=l,
            end=h,
            variants=vs,
            total_new=extra,
        )
        print(k, n, s, m, h, extra, flush=True)
        if sum(f.stat().st_size for f in CACHE.glob("*/*/*.npz")) > 8 * 2**30:
            raise RuntimeError("storage cap")
    atomic(
        LOG / "augment.json",
        dict(complete=True, new=extra, elapsed=time.monotonic() - started),
    )


if __name__ == "__main__":
    with lock("aux"):
        main()
