"""Check the entire numerical-to-network interface of the accelerated fixed path."""

import numpy as np
from common import LOG, lock, atomic
from hybrid import record
from cells import features
from predict5 import chemistry
from plan import load


def check():
    plan = load()
    diffs = []
    for i in range(128):
        p = np.array(plan["schedules"]["val"][i])
        q = chemistry(p, "D20swift")
        with np.load(record("val", i, 20, "deliver3")) as original:
            np.testing.assert_array_equal(q["events"], original["events"])
            np.testing.assert_array_equal(q["gids"], original["gids"])
            np.testing.assert_allclose(q["times"], original["times"], atol=1e-10)
            diffs.append(
                [
                    np.linalg.norm(q["y"] - original["y"])
                    / np.linalg.norm(original["y"]),
                    abs(features(q, 20) - features(original, 20)).max(),
                ]
            )
    diffs = np.asarray(diffs)
    np.savetxt(
        LOG / "fastpath.csv", diffs, delimiter=",", header="layer_rel,max_abs_feature"
    )
    results = dict(
        cases=len(diffs),
        max_relative=diffs.max(0)[0],
        max_abs_feature=float(diffs.max(0)[1]),
    )
    print(results)
    assert results["max_relative"] < 1.0e-8 and results["max_abs_feature"] < 2.0e-5
    atomic(LOG / "accelerated.json", results)


if __name__ == "__main__":
    with lock("aux"):
        check()
