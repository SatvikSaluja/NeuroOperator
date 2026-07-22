"""Indexed by external drive GID offset only. No NEURON import."""

import numpy as np


def events(p, ds=None):
    _a, _b, mu, d, seed, double = p
    seed = int(seed)
    out = np.full(69, -1000.0, dtype=float)
    for offset, n, s, m, sd in [
        (0, 24, seed, mu, 2.47),
        (24, 21, int(ds or seed) + 500, d, 3.85),
        (45, 24 * int(double), seed + 1000, mu + 8, 2.47),
    ]:
        for i in range(n):
            t = np.random.RandomState(s + i).normal(m, sd)
            if 0 < t <= 80:
                out[offset + i] = t
    return out


def radii():
    basket = [2, 0, 2]
    pyr = [2, 1, 2, 1, 0, 1, 2, 1, 2]
    return np.array(basket + pyr + basket + pyr + basket + pyr + pyr)


def groups(kind):
    indices = []
    for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
        for value in sorted(set(radii()[l:r])):
            j = np.where(radii()[l:r] == value)[0] + l
            indices.append(j.tolist())
    return indices
