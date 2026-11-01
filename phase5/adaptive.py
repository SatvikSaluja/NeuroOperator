"""Deterministic single-cell, local-time integrator. State carried on a common event clock."""

import ctypes as ct
from functools import lru_cache
import numpy as np
from common import MODELS
from engine import anatomy
from flow import activation
from solver_inputs import external


@lru_cache(maxsize=2)
def interface(lib="adaptive"):
    m = ct.CDLL(str((MODELS / (lib + ".so")).absolute())).adaptive
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    m.argtypes = (
        [ct.c_int, ct.c_int, i, i] + [d] * 5 + [ct.c_int] + [d] * 3 + [i] * 3 + [d]
    )
    m.restype = ct.c_int
    return m


@lru_cache(maxsize=4)
def transitions(method, density, ticks=40):
    return np.ascontiguousarray(
        np.stack(
            [
                activation((2 * ticks) / k, method, density)
                for k in [2, 3, 4, 5, 6, 8, 9, 10, 12, 16]
            ]
        )
    )


def integrate(
    p,
    maximum=4,
    slow=1.0,
    fast=6.0,
    potential=-44.0,
    fixed=False,
    stagger=True,
    baskets=True,
    method="bubble",
    density=4,
    kind="packed",
    v="base",
    e=None,
    lib="adaptive",
    closure=(0.0, 0.0, 0.0, 0.0),
    ticks=40,
):
    assert (
        ticks in (40, 80, 160, 320)
        and len(closure) == 4
        and lib in ("adaptive", "swift")
    )
    if ticks != 40:
        assert lib == "swift"
        lib = "swift" + str(ticks)
    if e is None:
        e = external(p, v)
    e = np.ascontiguousarray(e, "d")
    assert (
        len(p) == 6 and e.shape == (69,) and np.isfinite(e).all() and 1 <= density <= 16
    )
    assert maximum in (1, 2, 4, 8) and 0 < slow <= fast and kind in ("packed", "full")
    _, soma, order, geom, edges = anatomy(kind)
    assert (
        geom.shape[1] == 29
        and order.shape == (len(geom),)
        and soma.shape == (24,)
        and edges.shape == (1521, 6)
    )
    gain = np.array(
        [*p[:2], 1.0, 1.0 + 0.15 * (v == "nmda"), 1.0, 1.0 + 0.15 * (v == "gabab")], "d"
    )
    policy = np.array(
        [maximum, slow, fast, potential, fixed, stagger, baskets, *closure], "d"
    )
    assert np.isfinite(gain).all() and np.isfinite(policy).all()
    u = np.empty((24, 400))
    voltage = np.empty_like(u)
    spikes = np.zeros((24, 64), "i")
    counts = np.zeros(24, "i")
    steps = np.zeros((24, 9), "i")
    activity = np.zeros((24, 400, 2))
    assert policy.shape == (11,)
    tables = transitions(method, density, ticks)
    assert tables.shape == (10, (1040 * density + 3), 9)
    rc = interface(lib)(
        len(order),
        len(edges),
        soma,
        order,
        geom,
        edges,
        e,
        gain,
        tables,
        density,
        policy,
        u,
        voltage,
        spikes,
        counts,
        steps,
        activity,
    )
    if rc:
        raise ValueError(f"integrator status {rc}")
    assert (steps @ np.arange(9) == 80 * ticks).all()
    assert (
        np.all(activity[:, :, 0].sum(1) == steps.sum(1)) and np.isfinite(activity).all()
    )
    assert np.isfinite(u).all() and np.isfinite(voltage).all()
    cell = u.reshape(2, 12, 400)[:, 3:] * 1.0e-6
    t = np.zeros(400)
    stride = 2 * ticks // 5
    t[1:] = np.cumsum(np.full(stride * 399, 0.5 / ticks))[stride - 1 :: stride]
    cell[0] -= 0.0443e-6
    cell[1] -= np.where(t <= 37.0, -49.0502, 0.0034770508 * t - 51.231085) * 1.0e-6
    native = cell.sum(1)
    gids = np.repeat(np.arange(24), counts)
    actual = spikes[np.arange(64)[None, :] < counts[:, None]]
    ix = np.flatnonzero(e >= 0)
    return dict(
        y=native[:, ::5],
        dense=native,
        cell=cell,
        volt=voltage,
        gids=np.r_[gids, ix + 24].astype("i2"),
        times=np.r_[actual / ticks + 1.0e-10, e[ix]],
        events=e,
        spikes=spikes,
        counts=counts,
        steps=steps,
        activity=activity.astype("f"),
        n=ticks // maximum,
        ticks=ticks,
        p=np.asarray(p),
        variant=v,
    )


def smoke():
    from common import path
    from engine import run

    for s, i, v in [
        ("train", 0, "base"),
        ("train", 43, "swap"),
        ("train", 12, "nmda"),
        ("train", 25, "gabab"),
    ]:
        with np.load(path(s, i, 40, v)) as z:
            p = z["p"]
            ref = z["y"].sum(0)
            err = lambda q: np.linalg.norm(q["y"].sum(0) - ref) / np.linalg.norm(ref)
            a = integrate(p, maximum=1, v=v)
            print(s, i, v, err(a))
            assert err(a) < 3.0e-6
            for k in [2, 4]:
                cfg = dict(
                    n=40 // k,
                    delivery=3,
                    correct=[0.5 + 0.5 / k, 0.0, 0.5 - 0.5 / k],
                    method="bubble",
                    density=4,
                    e=a["events"],
                    variant=v,
                )
                b = run(p, kind="packed", **cfg)
                f = integrate(p, maximum=k, fixed=True, baskets=False, v=v)
                # Compare physical dipoles at the SAME 40/ms baseline. The old
                # 10/ms clock places t=37 just above 37 after 740 additions.
                aligned = b["y"].copy()
                tc = np.cumsum(np.full(74 * cfg["n"], 0.5 / cfg["n"]))[-1]
                if tc > 37:
                    aligned[1, 37] += 9.0e-6 * (0.0034770508 * tc - 51.231085 + 49.0502)
                diff = np.linalg.norm(aligned - f["y"]) / np.linalg.norm(b["y"])
                np.testing.assert_allclose(
                    b["volt"][:, :: cfg["n"] // 5], f["volt"], atol=2e-6
                )
                print(k, err(b), err(f), diff)
                assert diff < 1.0e-6
            for k in (2, 4, 8):
                r = integrate(p, maximum=k, v=v)
                print(k, err(r), r["steps"].sum() / (24 * 3200))
            p1 = p.copy()
            p1[1] += 0.1
            bad = integrate(p1, v=v)
            cur = integrate(p, v=v)
            np.testing.assert_array_equal(cur["y"][0], bad["y"][0])
            np.testing.assert_array_equal(cur["steps"][:12], bad["steps"][:12])


if __name__ == "__main__":
    smoke()
