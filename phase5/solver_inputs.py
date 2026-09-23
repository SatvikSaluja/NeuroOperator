import numpy as np
from events import events


def external(p, variant):
    e = events(p)
    if variant == "swap":
        rng = np.random.default_rng(int(p[4]) + 345)
        for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
            e[l:r] = rng.permutation(e[l:r])
    return e
