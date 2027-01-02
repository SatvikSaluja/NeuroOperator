from hh import P, profiles, simulate
from pathlib import Path
import numpy as np, pandas as pd, os, sys, time, json
from scipy.signal import resample_poly
from scipy.special import expit


def hh(seed, n):
    p = profiles(seed, n)
    return [
        (str(i), v, t[2] / 10, None, "hh", 0)
        for i, (t, v) in enumerate(zip(p, simulate(p)))
    ]


def observe(y, code, seed, rate=50):
    rng = np.random.default_rng(seed)
    N = len(y)
    hz = 5
    sd = 0
    off = 0
    if code == "train":
        hz = rng.choice([2, 10, 25])
        case = rng.integers(5)
        if case == 1:
            code = "jitter"
        elif case == 2:
            code = "block"
        if case in [0, 3, 4]:
            code = "drop" + str(rng.choice([0, 10, 30, 50, 75]))
        if case == 3:
            sd = rng.choice([0.5, 1.0, 2.0])
    elif code.startswith("rate"):
        hz = float(code[4:])
    elif code.startswith("noise"):
        sd = float(code[5:])
    elif code == "ar":
        sd = 2.0
    step = round(rate / hz)
    if code == "phase":
        off = rng.integers(1, step)
    i = np.arange(off or step, N - 1, step)
    if code.startswith("drop"):
        i = i[rng.random(len(i)) >= float(code[4:]) / 100]
    if code == "block":
        i = i[abs(i / N - 0.5) > 0.15]
    if code == "jitter":
        w = (step - 1) // 3
        i = i + rng.integers(-w, w + 1, len(i))
    if code == "irregular":
        i = np.sort(rng.choice(np.arange(1, N - 1), size=len(i), replace=False))
    if code == "variable":
        i = np.cumsum(rng.integers(3, 18, N))
        i = i[i < N - 1]
    i = np.unique(np.r_[0, i[(i > 0) & (i < N - 1)], N - 1]).astype(int)
    v = y[i].astype(float).copy()
    if code == "filter":
        f = resample_poly(y, 1, step, padtype="line")
        v[:-1] = f[: len(i) - 1]
    if sd:
        e = rng.normal(0, sd, len(i))
        if code == "ar":
            for j in range(1, len(i)):
                e[j] = 0.9 * e[j - 1] + np.sqrt(0.19) * e[j]
        v += e
    return i, v, sd


def features(t, v, sd, amp, q):
    # Train-time shape (n_queries,45). This routine has no reference-array argument.
    dt = np.diff(t)
    weight = np.r_[dt[0], dt[:-1] + dt[1:], dt[-1]] / 2
    j = np.searchsorted(t, q, side="right").clip(1, len(t) - 1)
    idx = j[:, None] + np.arange(-3, 3)
    valid = (idx >= 0) & (idx < len(t))
    idx = idx.clip(0, len(t) - 1)
    signed = t[idx] - q[:, None]
    dv = v[idx]
    cw = weight[idx] * valid
    gap = dt[j - 1]
    near = np.min(np.abs(signed), 1)
    frac = (q - t[j - 1]) / gap
    base = np.interp(q, t, v)
    delta = np.abs(v[j] - v[j - 1])
    quad = np.stack([(v + 65) / 30, expit((v + 20) / 5)], 1)
    phase = t[:, None] * np.array([0.1, 1, 6])
    z = (
        (weight[:, None] * quad).T
        @ np.c_[np.ones(len(t)), np.sin(phase), np.cos(phase)]
        / (t[-1] - t[0])
    )
    glob = np.tile(z.ravel(), (len(q), 1))
    # 0:6 voltage,6:12 lags,12:18 measure,18:24 auxiliary,24:31 clocks,31:45 global
    return np.c_[
        (dv + 65) / 30,
        np.sign(signed) * np.log1p(abs(signed) * 10),
        cw,
        (base + 65) / 30,
        frac,
        np.log1p(gap * 10),
        near,
        sd + 0 * q,
        amp + 0 * q,
        q / 64,
        np.sin(q * 0.1),
        np.cos(q * 0.1),
        np.sin(q),
        np.cos(q),
        np.sin(q * 6),
        np.cos(q * 6),
        glob,
    ].astype("f")


def design(y, amp, code, seed, rate=50):
    i, v, sd = observe(y, code, seed, rate)
    q = np.arange(len(y)) / rate
    return features(q[i], v, sd, amp, q), i, v, sd
