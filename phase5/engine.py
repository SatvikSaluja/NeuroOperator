"""Independent numerical approximation of this specific exported circuit."""

import ctypes as ct
import time
from functools import lru_cache

import numpy as np
from common import MODELS, ROOT, path
from solver_inputs import external
from flow import activation


@lru_cache(maxsize=12)
def anatomy(kind):
    with np.load(ROOT / "cable" / (kind + ".npz")) as f:
        return tuple(f[x] for x in ["counts", "somas", "order", "nodes", "edges"])


@lru_cache(maxsize=2)
def engine(lib="cable"):
    library = ct.CDLL(str((MODELS / (lib + ".so")).absolute()))
    m = library.simulate
    m._library = library
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    m.argtypes = (
        [ct.c_int] * 3
        + [integer] * 3
        + [real] * 6
        + [integer] * 2
        + [ct.c_int] * 3
        + [real]
    )
    m.restype = ct.c_int
    return m


def run(
    p,
    n=40,
    kind="full",
    e=None,
    variant="base",
    lib="cable",
    calcium=0,
    delivery=0,
    correct=(1.0, 0.0, 0.0),
    density=0,
    method="exact",
):
    assert 10 <= n <= 80 and len(p) == 6
    fn = engine(lib)
    cnt, soma, order, a, edges = anatomy(kind)
    if e is None:
        e = external(p, variant)
    e = np.ascontiguousarray(e, dtype="d")
    assert e.shape == (69,) and np.isfinite(e).all()
    gain = np.array(
        [
            *p[:2],
            1.0,
            1.0 + 0.15 * (variant == "nmda"),
            1.0,
            1.0 + 0.15 * (variant == "gabab"),
            *correct,
        ],
        "d",
    )
    assert gain.shape == (9,) and np.isfinite(gain).all()
    T = 80 * n
    # The C++ entry point only accepts the trusted pinned geometry.
    assert (
        a.shape == (len(a), 29)
        and cnt.shape == (3,)
        and soma.shape == (24,)
        and order.shape == (len(a),)
        and edges.shape == (1521, 6)
    )
    raw = np.zeros((24, T))
    v = np.empty_like(raw)
    spikes = np.zeros((24, 64), "i")
    ng = np.zeros(24, "i")
    rc = fn(
        len(a),
        n,
        len(edges),
        cnt,
        soma,
        order,
        a,
        edges,
        e,
        gain,
        raw,
        v,
        spikes,
        ng,
        density,
        delivery,
        calcium,
        activation(n, method, density),
    )
    if rc:
        raise ValueError(rc)
    # Keep the historical end-of-step ticks as features for old checkpoints.
    # Also expose the actual interpolated emission used to schedule contacts.
    sent = spikes.astype(float) / n
    if delivery >= 3:
        g, j = np.nonzero(spikes)
        k = spikes[g, j]
        left = v[g, k - 1]
        fraction = -left / (v[g, k] - left)
        K = 40 // n
        sent[g, j] = ((k - 1) * K + np.ceil(fraction * K).clip(1, K)) * 0.025
    cell = raw.reshape(2, 12, T)[:, 3:] * 1.0e-6
    # NEURON advances time in two half increments. t=0 is the initial sample.
    t = np.zeros(T)
    t[1:] = np.cumsum(np.full(2 * (T - 1), 0.5 / n))[1::2]
    cell[0] -= 0.0443e-6
    cell[1] -= np.where(t <= 37.0, -49.0502, 0.0034770508 * t - 51.231085) * 1.0e-6
    native = cell.sum(1)
    return {
        "y": native[:, ::n],
        "native": native,
        "cell": cell,
        "volt": v,
        "spikes": spikes,
        "emission": sent,
        "counts": ng,
    }


def check(i, n, **kw):
    with np.load(path("train", i, n)) as d:
        start = time.perf_counter()
        r = run(d["p"], n, **kw)
        sec = time.perf_counter() - start
        dv = abs(r["volt"][:, :: n // 5] - d["volt"])
        y = d["y"].sum(0)
        x = r["y"].sum(0)
        rel = np.linalg.norm(y - x) / np.linalg.norm(y)
        active = np.flatnonzero(dv.max(0) > 1.0e-3)
        ex = d["gids"] < 24
        gids = d["gids"][ex]
        ts = np.round(d["times"][ex] * n).astype("i")
        mismatch = []
        for j in range(24):
            q = ts[gids == j]
            p = r["spikes"][j, : r["counts"][j]]
            if not np.array_equal(q, p):
                mismatch.append((j, q.tolist(), p.tolist()))
        print(
            i,
            n,
            kw,
            round(sec, 4),
            f"rel={rel:.7f}",
            np.round(dv.max(0)[[0, 1, 5, 25, 75, 130, 200, 300]], 6),
            active[:1] / 5,
            len(mismatch),
            mismatch[:1],
            flush=True,
        )


if __name__ == "__main__":
    for i in [0, 1]:
        for ca in range(4):
            check(i, 40, calcium=ca)
