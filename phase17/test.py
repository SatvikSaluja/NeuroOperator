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
