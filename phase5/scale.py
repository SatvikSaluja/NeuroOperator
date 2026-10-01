"""Follow the validation learning curve under increased optimization time."""

import time
from hybrid import guard
from common import lock, LOG, atomic
from refine import files, recipient


def main():
    stop = time.monotonic() + 4600
    jobs = [(2048, 9600, 11), (4096, 3200, 11), (4096, 9600, 11), (8192, 3200, 11)] + [
        (8192, 9600, s) for s in [11, 29, 67]
    ]
    atomic(LOG / "scale_jobs.json", jobs)
    for k, (count, steps, seed) in enumerate(jobs):
        guard(stop)
        while not (mode := files(20, count)):
            guard(stop)
            time.sleep(15)
        atomic(LOG / "scale.json", dict(index=k, count=count, steps=steps, seed=seed))
        recipient(20, mode, count, steps, seed, stop)
    atomic(LOG / "scale.json", dict(complete=True, total=len(jobs)))


if __name__ == "__main__":
    with lock("neural"):
        main()
