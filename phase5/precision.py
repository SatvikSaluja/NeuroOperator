"""Larger recipient models and temporal objective comparisons at fixed budget."""

import os, time
from cell_search import train
from common import lock


def candidate(n, count, steps, arm, seed=11, **changes):
    cfg = dict(
        n=n,
        count=count,
        steps=steps,
        mode="full",
        aux=1,
        spectral=True,
        seed=seed,
        name=f"{arm}-{n}-{count}-{steps}-{seed}",
    )
    return dict(cfg, **changes)


def main():
    os.nice(8)
    stop = time.monotonic() + 1600
    for change in [
        dict(width=24, depth=4),
        dict(loss="derivative"),
        dict(loss="spectrum"),
        dict(loss="peak"),
    ]:
        name = "wide" if "width" in change else change["loss"]
        train(candidate(20, 2048, 3200, name, **change), stop)
    train(candidate(20, 2048, 9600, "sustain"), stop)


if __name__ == "__main__":
    with lock("neural"):
        main()
