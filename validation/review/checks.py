"""Small exact checks for the reviewer questions, independent of model training."""

from fractions import Fraction as F
from itertools import product
from math import ceil, log2


def rises(path):
    return sum(a < b for a, b in zip(path, path[1:]))


def possible(pattern):
    pins = [(i, x) for i, x in enumerate(pattern) if x != 2]
    if not pins:
        return set(range(len(pattern) // 2 + 1))
    first, last = pins[0], pins[-1]
    lo = 0
    hi = (first[0] + first[1]) // 2 + (len(pattern) - last[0] - last[1]) // 2
    for (u, a), (v, b) in zip(pins, pins[1:]):
        lo += int(a < b)
        hi += (v - u + b - a) // 2
    return set(range(lo, hi + 1))


def check_counts():
    checked = 0
    for n in range(1, 10):
        for pattern in product(range(3), repeat=n):
            outcomes = set()
            for fill in product(range(2), repeat=pattern.count(2)):
                values = iter(fill)
                outcomes.add(rises([next(values) if x == 2 else x for x in pattern]))
            assert outcomes == possible(pattern), pattern
            checked += 1
    assert ceil(log2(3176 // 2 + 1)) == 11
    return checked


def check_other_cases():
    # Left slope +2 and right slope -1 permit height 2/3 at t=1/3 with endpoints zero.
    t = F(1, 3)
    assert min(2 * t, 1 - t) == F(2, 3)

    # Mesh residual at cell center is independent of cell width.
    def residual(f):
        return 4 * f * (1 - f) * (F(12, 1000) + F(1, 10) * f * (1 - f))

    assert residual(0) == residual(1) == 0 and residual(F(1, 2)) == F(37, 1000)
    # Copying a binary observation changes the product likelihood.
    prior = F(1, 2)
    likelihood = F(4, 5)

    def posterior(p):
        return p * prior / (p * prior + (1 - p) * (1 - prior))

    assert posterior(likelihood) == F(4, 5)
    assert likelihood**2 / (likelihood**2 + (1 - likelihood) ** 2) == F(16, 17)
    # Ordered prediction by averaging a violating pair. Check aggregate loss and a component failure.
    for x, y, a, b in product(range(6), repeat=4):
        if x <= y or a > b:
            continue
        z = F(x + y, 2)
        for power in [1, 2]:
            assert (
                abs(z - a) ** power + abs(z - b) ** power
                <= abs(x - a) ** power + abs(y - b) ** power
            )
    assert abs(F(1) - 2) > abs(2 - 2)  # (2,0) projected to (1,1) with truth (2,2).


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(check_counts(), "partial binary traces matched exhaustive enumeration")
    check_other_cases()
    print("Exact arithmetic boundary cases passed")
