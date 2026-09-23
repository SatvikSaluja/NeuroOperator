"""Learn local relaxation from known rate laws, with no trajectory labels.

At fixed voltage, gates decay toward equilibrium by a scalar fraction k in [0,1].
Fit continuous piecewise linear or quadratic activations to k by the L2 projection.
Cell-local quadratic modes are eliminated before a symmetric tridiagonal solve.
"""

from functools import lru_cache

import numpy as np
from common import ROOT
from scipy.linalg import solve_banded

SIZES = (200, 199, 641)


@lru_cache(maxsize=1)
def rates():
    from engine import engine

    fn = engine()._library.channel_data
    fn.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")]
    fn.restype = None
    t = np.empty((sum(SIZES) + 3, 3, 2))
    fn(t)
    assert np.isfinite(t).all() and t[:, :, 1].min() > 0
    return np.split(t, [201, 401])


def project(rate, dt, method, density):
    # Independent least squares for three parallel gates on one native table.
    N = (len(rate) - 1) * density
    x = np.arange(N + 1) / density
    a = np.stack(
        [np.interp(x, np.arange(len(rate)), r) for r in rate.reshape(-1, 6).T], 1
    ).reshape(N + 1, 3, 2)
    eq, tau = a[:, :, 0], a[:, :, 1]
    w = -np.expm1(-dt / tau)
    q = np.zeros_like(w)
    if method != "lookup":
        s, mass = np.polynomial.legendre.leggauss(8)
        s = (s + 1.0) * 0.5
        basis = np.stack([1.0 - s, s, s * (1.0 - s)])
        M = (basis * mass) @ basis.T
        t = tau[:-1, None, :] * (1.0 - s[:, None]) + tau[1:, None, :] * s[:, None]
        rhs = np.einsum("iq,bqj->bij", basis * mass, -np.expm1(-dt / t))
        if method == "bubble":
            C = M[:2, :2] - np.outer(M[:2, 2], M[2, :2]) / M[2, 2]
            y = rhs[:, :2] - rhs[:, 2, None, :] * (M[:2, 2] / M[2, 2])[None, :, None]
        else:
            assert method == "fit"
            C = M[:2, :2]
            y = rhs[:, :2]
        ab = np.zeros((3, N + 1))
        ab[0, 1:] = C[0, 1]
        ab[2, :-1] = C[1, 0]
        ab[1, :-1] += C[0, 0]
        ab[1, 1:] += C[1, 1]
        b = np.zeros_like(w)
        b[:-1] += y[:, 0]
        b[1:] += y[:, 1]
        w = solve_banded((1, 1), ab, b)
        if method == "bubble":
            q[:-1] = (rhs[:, 2] - M[2, 0] * w[:-1] - M[2, 1] * w[1:]) / M[2, 2]
    # Quadratic Bernstein controls are sufficient for convex relaxation.
    assert np.all((w >= 0) & (w <= 1))
    control = (w[:-1] + w[1:] + q[:-1]) * 0.5
    assert np.all((control >= 0) & (control <= 1))
    return np.column_stack([eq, w, q])


@lru_cache(maxsize=24)
def activation(n, method, density):
    if method == "exact":
        assert density == 0
        return np.zeros((3, 9))
    assert 1 <= density <= 64
    return np.concatenate([project(a, 1.0 / n, method, density) for a in rates()])


if __name__ == "__main__":
    from time import perf_counter

    for method in ["lookup", "fit", "bubble"]:
        for density in [1, 2, 4, 8]:
            start = perf_counter()
            a = activation(40, method, density)
            print(method, density, a.shape, perf_counter() - start)
            np.save(ROOT / f"models/{method}-{density}.npy", a)
