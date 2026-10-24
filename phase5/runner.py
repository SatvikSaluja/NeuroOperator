"""Small bounded batches with a single writer per atomic result, and fail-fast reporting."""

import json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from common import LOG, ROOT, atomic, lock, log, resources


def run_jobs(name, jobs, call, ready, maxworkers=4, max_seconds=6200):
    assert maxworkers <= 5 and max_seconds <= 6900 and len(set(jobs)) == len(jobs)
    with lock(name):
        start = time.monotonic()
        todo = [j for j in jobs if not ready(j)]
        done = len(jobs) - len(todo)
        futures = {}
        outcome = "running"
        status = LOG / (name + ".json")

        def update():
            atomic(
                status,
                dict(
                    pid=os.getpid(),
                    status=outcome,
                    total=len(jobs),
                    done=done,
                    active=len(futures),
                    remaining=len(jobs) - done,
                    elapsed=round(time.monotonic() - start, 3),
                ),
            )

        log("begin", name=name, total=len(jobs), cached=done)
        update()
        with ProcessPoolExecutor(
            max_workers=maxworkers, mp_context=get_context("spawn")
        ) as pool:
            while todo or futures:
                cap = resources()
                if (
                    (ROOT / "STOP").exists()
                    or time.monotonic() - start >= max_seconds
                    or not cap["workers"]
                ):
                    outcome = "paused"
                if cap["diskGB"] < 50:
                    outcome = "paused"
                active = min(cap["workers"], maxworkers)
                while todo and outcome == "running" and len(futures) < active:
                    job = todo.pop(0)
                    futures[pool.submit(call, job)] = job
                if not futures:
                    break
                for f in wait(futures, return_when=FIRST_COMPLETED)[0]:
                    job = futures.pop(f)
                    try:
                        f.result()
                        assert ready(job), job
                    except BaseException:
                        outcome = "failed"
                        log(
                            "batch_error",
                            name=name,
                            job=job,
                            traceback=traceback.format_exc(),
                        )
                        update()
                        raise
                    done += 1
                    if done % 16 == 0 or done == len(jobs):
                        print(
                            name,
                            done,
                            len(jobs),
                            round(time.monotonic() - start, 2),
                            flush=True,
                        )
                update()
        outcome = "complete" if done == len(jobs) else "paused"
        log(
            "end",
            name=name,
            outcome=outcome,
            total=len(jobs),
            done=done,
            seconds=time.monotonic() - start,
        )
        update()
        if todo:
            raise SystemExit(
                "Stopped safely. Resume the same command to finish pending jobs."
            )
