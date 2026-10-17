"""Pinned evoked inputs, with exactly the same independent scalar generator streams as HNN."""

import numpy as np


def evoked(p):
    a, b, mu, d, seed, double = p
    seed = int(seed)
    rng = np.random.RandomState(0)
    out = np.full(69, -1000.0)
    for start, n, s, m, sd in [
        (0, 24, seed, mu, 2.47),
        (24, 21, seed + 500, d, 3.85),
        (45, 24 * int(double), seed + 1000, mu + 8, 2.47),
    ]:
        for j in range(n):
            # Reset both MT19937 and the cached normal for each recipient.
            rng.seed(s + j)
            x = rng.normal(m, sd)
            if 0 < x <= 80:
                out[start + j] = x
    return out


def external(p, variant):
    e = evoked(p)
    if variant == "swap":
        rng = np.random.default_rng(int(p[4]) + 345)
        for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
            e[l:r] = rng.permutation(e[l:r])
    return e


if __name__ == "__main__":
    import time
    from events import events
    from plan import load
    from common import LOG, atomic

    rows = np.array(load()["schedules"]["train"][:256])
    rows[::2, 5] = 1
    times = {}
    arrays = []
    for func in [events, evoked]:
        tic = time.perf_counter()
        arrays.append(np.stack([func(p) for p in rows]))
        times[func.__name__] = (time.perf_counter() - tic) / len(rows)
    np.testing.assert_array_equal(*arrays)
    print(len(rows), times)
    atomic(
        LOG / "events.json", dict(cases=len(rows), seconds_per_row=times, bitwise=True)
    )
