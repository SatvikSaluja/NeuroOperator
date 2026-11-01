"""Predeclared correction controls on the fitted-integration candidates."""

import time
from common import LOG, lock, atomic
from adapt_train import ready, dataset, ridge
from cell_search import train
from precision import candidate
from hybrid import guard

N = {"F20": 20, "F10": 10, "Fvar": 5}
R = {"F20": 0.04, "F10": 0.12, "Fvar": 0.05}


def main():
    stop = time.monotonic() + 3400
    trials = [(m, 512, 1200, 11) for m in N] + [
        (m, 2048, 3200, s) for s in (11, 29, 67) for m in N
    ]
    atomic(LOG / "fitted_train_queue.json", trials)
    for idx, (m, count, steps, seed) in enumerate(trials):
        guard(stop)
        while not ready(m, count):
            time.sleep(12)
            guard(stop)
        ridge(m, count)
        atomic(
            LOG / "fitted_state.json",
            dict(index=idx, total=len(trials), method=m, seed=seed),
        )
        cfg = candidate(
            N[m],
            count,
            steps,
            "adaptive-" + m + "-full",
            seed,
            numerical=m,
            residual=R[m],
            lr=0.002,
            mode="full",
        )
        train(cfg, stop, lambda n, c: (dataset(m, "train", c), dataset(m, "val", 128)))
    atomic(LOG / "fitted_state.json", dict(complete=True, count=len(trials)))


if __name__ == "__main__":
    with lock("neural"):
        main()
