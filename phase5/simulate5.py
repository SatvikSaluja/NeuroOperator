"""CPU-only HNN queue. Commits every single simulation with atomic rename."""

import argparse
import hashlib
import os
import resource
import time
import traceback
from multiprocessing import get_context

import numpy as np
from common import CAP, LOG, ROOT, STORE, atomic, lock, log, path, resources
from plan import expand, load, parameters


def init():
    global solver
    from solver import solve

    solver = solve


def calculate(item):
    job, p = item
    target = path(*job)
    try:
        if target.exists():
            return job, 0, 0, 0, None
        _s, _i, n, v = job
        data = solver(p, n, v)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data)
        with np.load(tmp) as a:
            assert a["y"].shape == (2, 80) and int(a["n"]) == n
            np.testing.assert_array_equal(a["p"], p)
        size = tmp.stat().st_size
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(target)
        return (
            job,
            float(data["seconds"]),
            size,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            digest,
        )
    except Exception:  # noqa: BLE001 - serialize remote NEURON failure for the ledger
        return job, -1, 0, 0, traceback.format_exc()


def run(limit):
    start = time.monotonic()
    plan = load()
    pending = [j for j in expand(plan) if not path(*j).exists()]
    total = plan["count"]
    done = total - len(pending)
    size = sum(f.stat().st_size for f in STORE.glob("*/*.npz"))
    missing = len(pending)
    failed = 0
    attempted = 0
    status = {
        "pid": os.getpid(),
        "total": total,
        "initial": done,
        "start": time.time(),
        "manifest": (ROOT / "queue.sha").read_text().strip(),
    }

    def update(reason):
        status.update(
            done=done,
            failed=failed,
            attempted=attempted,
            pending=total - done,
            reason=reason,
            elapsed=round(time.monotonic() - start, 1),
            bytes=size,
            updated=time.time(),
        )
        atomic(LOG / "simulation.json", status)

    update("starting")
    log("sim_start", **status)
    if not pending:
        update("complete")
        return
    ctx = get_context("spawn")
    try:
        with ctx.Pool(
            CAP["max_workers"],
            initializer=init,
            maxtasksperchild=CAP["worker_lifetime"],
        ) as pool:
            while attempted < min(missing, limit):
                resource_info = resources()
                status.update(resource_info)
                w = resource_info["workers"]
                if (
                    not w
                    or size >= CAP["max_store_gib"] * 2**30
                    or time.monotonic() - start > 3600 * CAP["simulation_hours"]
                    or (ROOT / "STOP").exists()
                ):
                    update("paused by resource cap or STOP")
                    break
                batch = pending[attempted : min(attempted + w * 4, limit)]
                # Queue at most w tasks at a time. Keep a fixed pool to avoid forking live NEURON.
                for k in range(0, len(batch), w):
                    items = [(j, parameters(plan, j)) for j in batch[k : k + w]]
                    results = pool.map_async(calculate, items, chunksize=1).get(
                        timeout=CAP["max_running_seconds_per_batch"]
                    )
                    with (LOG / "records.tsv").open("a") as record:
                        for job, sec, sz, rss, digest in results:
                            attempted += 1
                            if sec < 0:
                                failed += 1
                                log("sim_failed", job=job, error=digest)
                                continue
                            done += 1
                            size += sz
                            if sz:
                                print(
                                    *job,
                                    round(sec, 6),
                                    sz,
                                    rss,
                                    digest,
                                    sep="\t",
                                    file=record,
                                )
                    if failed >= CAP["max_failures"]:
                        raise RuntimeError("simulation failure limit")
                status["last"] = batch[-1]
                update("running")
                if attempted % 200 < len(batch):
                    log("sim_progress", **status)
            else:
                update("complete" if done == total else "bounded batch ended")
    except BaseException:
        update("error")
        log("sim_error", error=traceback.format_exc())
        raise
    finally:
        log("sim_exit", **status)
    if failed:
        raise RuntimeError("incomplete simulations, see ledger")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=CAP["max_simulations"])
    args = parser.parse_args()
    with lock("sim"):
        run(args.limit)
