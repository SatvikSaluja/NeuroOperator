"""Confirm which feature changes enable spectral recipient correction."""

import os
import time

from cell_search import train
from common import lock


def main():
    os.nice(8)
    stop = time.monotonic() + 1500
    for mode, aux, seed, count, steps in [
        ("dip", 1, 11, 1024, 800),
        ("volt", 1, 11, 1024, 800),
        ("receptor", 1, 11, 1024, 800),
        ("full", 0, 11, 1024, 800),
        ("full", 1, 11, 256, 800),
        ("full", 1, 11, 512, 800),
        ("full", 1, 11, 2048, 800),
    ] + [("full", 1, seed, 2048, 3200) for seed in (11, 29, 67)]:
        name = f"local-{mode}-{aux}-{seed}-{count}-{steps}"
        train(
            {
                "name": name,
                "n": 20,
                "count": count,
                "seed": seed,
                "steps": steps,
                "mode": mode,
                "aux": aux,
                "spectral": True,
            },
            stop,
        )


if __name__ == "__main__":
    with lock("neural"):
        main()
