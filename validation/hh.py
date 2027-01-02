import os, ctypes, subprocess, time, json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import exprel, expit
from scipy.interpolate import PchipInterpolator

from settings import BUILD as P


def profiles(seed, n):
    return np.random.default_rng(seed).uniform(
        [0.85, 0.85, 5], [1.15, 1.15, 17], (n, 3)
    )


def simulate(p, k=4, N=3176):
    P.mkdir(parents=True, exist_ok=True)
    so = P / "hh.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(so)
    y = np.empty((len(p), N))
    p = np.ascontiguousarray(p, dtype="d")
    assert p.shape == (len(y), 3)
    fn = ctypes.CDLL(str(so.resolve())).run
    fn.restype = None
    fn(len(p), N - 1, k, ctypes.c_void_p(p.ctypes.data), ctypes.c_void_p(y.ctypes.data))
    assert np.isfinite(y).all()
    return y


def reference(p, t):
    def rates(v):
        return np.array(
            [
                1 / exprel(-(v + 40) / 10),
                0.07 * np.exp(-(v + 65) / 20),
                0.1 / exprel(-(v + 55) / 10),
            ]
        ), np.array(
            [
                4 * np.exp(-(v + 65) / 18),
                expit((v + 35) / 10),
                0.125 * np.exp(-(v + 65) / 80),
            ]
        )

    a, b = rates(-65)
    state = np.r_[-65, a / (a + b)]
    out = np.zeros_like(t, dtype=float)
    for u, v, I in [(0, 8, 0), (8, 56, p[2]), (56, max(t.max(), 63.5), 0)]:

        def rhs(_, x):
            z, m, h, n = x
            a, b = rates(z)
            return [
                I
                + 120 * p[0] * m**3 * h * (50 - z)
                + 36 * p[1] * n**4 * (-77 - z)
                + 0.3 * (-54.387 - z),
                *(a - (a + b) * x[1:]),
            ]

        sol = solve_ivp(
            rhs,
            (u, v),
            state,
            rtol=2e-10,
            atol=1e-11,
            method="DOP853",
            dense_output=True,
        )
        assert sol.success
        state = sol.y[:, -1]
        sel = (t >= u) & (t <= v)
        out[sel] = sol.sol(t[sel])[0]
    return out


if __name__ == "__main__":
    p = profiles(28001, 64)
    start = time.perf_counter()
    y = simulate(p)
    elapsed = time.perf_counter() - start
    t = np.arange(3176) / 50
    err = abs(y[:8] - simulate(p[:8], 8)).max()
    print("64 profiles seconds", elapsed, "half", err)
    e = max(abs(a - reference(b, t)).max() for a, b in zip(y[:8], p[:8]))
    print("DOP853", e)
    assert max(e, err) < 0.05
    rng = np.random.default_rng(28001)
    r = []
    for a in y:
        ix = np.r_[0, np.arange(10, 3175, 10)[rng.random(317) < 0.7], 3175]
        h = np.setdiff1d(np.arange(3176), ix)
        r.append(
            [
                np.mean((a[h] - v) ** 2) ** 0.5
                for v in [PchipInterpolator(ix, a[ix])(h), np.interp(h, ix, a[ix])]
            ]
        )
    x, b = np.array(r).T
    sd = (x - b).std(ddof=1)
    raw = int(np.ceil((3.524 * sd / (0.1 * x.mean())) ** 2))
    res = dict(
        cpu_wall_including_compile=elapsed,
        half=err,
        independent=e,
        pchip=x.mean(),
        linear=b.mean(),
        sd=sd,
        raw=raw,
        n=max(128, min(512, raw)),
    )
    print(res)
    (P / "results").mkdir(exist_ok=True)
    (P / "results/pilot.json").write_text(json.dumps(res, indent=2))
