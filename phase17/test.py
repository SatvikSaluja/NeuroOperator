from pilot import *

M = np.eye(30)
y = np.linspace(-1, 1, 30)
np.testing.assert_allclose(solve(M, y, M), np.clip(y / 2, -0.15, 0.15))
for k in ["iso", "weak", "smooth"]:
    calls = []

    def sim(u):
        calls.append(u)
        return u

    r = path(M, 0 * y, y, penalty(M, k), sim, False, 4)
    assert len(calls) == 4 and all(abs(x).max() <= 0.15 for x in calls)
print("bounds and call counts passed")
from trajectory import optimize

for method in [
    "trf",
    "gn",
    "damped",
    "iso",
    "weak",
    "smooth",
    "updated",
    "tsvd",
    "discrepancy",
    "gcv",
    "matched",
]:
    calls = []
    r, total, status = optimize(method, M, y * 0, y, sim, 1, 1, 0.1)
    assert total == 2 * len(calls) <= 1024 and r
    assert max(np.max(abs(a)) for a in calls) <= 0.15000001
print("trajectory fixtures passed")
