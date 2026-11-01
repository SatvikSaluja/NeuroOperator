"""Held-out, original HNN integrations. Only run after the model lock."""

import sys
import numpy as np
from common import path
from cases import SMALL, vector, target, persist, signature
from protocol import locked, RESULT
from runner import run_jobs

REPLAYS = ["center", "P4", "D20", "D20net", "mid8net", "F20net", "p54net", "reference"]


def execute(job):
    from solver import solve

    i, key = job
    p = vector("final", i, key if key in SMALL or key == "support" else "base")
    if key.startswith("mean_"):
        name = key.removeprefix("mean_")
        with np.load(RESULT / "decode.npz") as f:
            assert str(f["lock"]) == signature()
            np.testing.assert_array_equal(f["truth"][i], p[:2])
            p[:2] = f[name][i, 0]
    z = solve(p, 40)
    with np.load(path("final", i, 40)) as ref:
        np.testing.assert_array_equal(ref["events"], z["events"])
        if key == "check":
            for k in ["y", "native", "volt", "cell", "times", "gids"]:
                np.testing.assert_array_equal(ref[k], z[k])
    persist(target(i, key), z)


def ready(job):
    p = target(*job)
    if not p.is_file():
        return False
    with np.load(p) as f:
        assert str(f["lock"]) == signature()
    return True


def main():
    locked()
    args = sys.argv
    if args[1] == "replay":
        jobs = [(i, "mean_" + k) for i in range(64) for k in REPLAYS]
    elif args[1] == "contrast":
        jobs = (
            [(i, "check") for i in range(16)]
            + [(i, "support") for i in range(64)]
            + [(i, v) for i in range(32) for v in SMALL]
        )
    else:
        raise ValueError(args[1])
    run_jobs(
        "hnn_" + args[1],
        jobs,
        execute,
        ready,
        maxworkers=int(args[2]) if len(args) > 2 else 3,
    )


if __name__ == "__main__":
    main()
