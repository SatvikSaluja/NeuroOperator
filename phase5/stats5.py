"""Schedule-level statistics and immutable evaluation readers."""

import csv
from functools import lru_cache
import numpy as np
from common import path
from cases import SIZE, SMALL, target, dest, vector, signature
from protocol import RESULT, SETS


def write(name, rows):
    p = RESULT / name
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


@lru_cache(maxsize=8)
def weights(n):
    rng = np.random.default_rng(7111 + n)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=10000).astype(float) / n


def limits(z, alpha=0.05):
    return tuple(np.quantile(z, [alpha / 2, 1 - alpha / 2]))


def ci(z, alpha=0.05):
    z = np.asarray(z, dtype=float)
    assert z.ndim == 1 and np.isfinite(z).all()
    return limits(weights(len(z)) @ z, alpha)


def compare(z):
    l, h = ci(z)
    return dict(mean=np.mean(z), low=l, high=h)


def rel(a, b):
    return np.linalg.norm(a - b, axis=-1) / np.maximum(
        np.linalg.norm(b, axis=-1), 1e-15
    )


def squared(z):
    return (z * z).reshape(len(z), -1).sum(1)


def correlation(a, b):
    x = a - a.mean(-1, keepdims=True)
    y = b - b.mean(-1, keepdims=True)
    return (x * y).sum(-1) / (
        np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    ).clip(1.0e-24)


def shape_stats(z, y):
    # Delay coordinates of the two observed projections. Center each channel,
    # not each time sample. CKA is invariant to a common rotation or rescaling.
    def trajectory(a):
        x = np.concatenate([a[:, :, j : j + 76] for j in [0, 1, 2, 4]], 1)
        return x - x.mean(-1, keepdims=True)

    def cov(x, y):
        return x @ y.transpose(0, 2, 1)

    def sq(a):
        return (a * a).sum((1, 2))

    x = trajectory(z)
    t = trajectory(y)
    a, b, c = cov(x, x), cov(t, t), cov(x, t)
    pr = lambda q: q.trace(axis1=1, axis2=2) ** 2 / sq(q).clip(1.0e-40)
    return sq(c) / (sq(a) * sq(b)).clip(1.0e-80) ** 0.5, abs(pr(a) - pr(b))


def waveform(z, y):
    x = z.sum(1)
    t = y.sum(1)
    power = lambda a: np.sum((a - a.mean(1, keepdims=True)) ** 2, 1)
    spec = lambda a: np.fft.rfft(a, axis=-1)[:, 1:]
    peak = lambda a: np.argmax(abs(a), 1)
    freq = lambda a: peak(spec(a)) * 12.5 + 12.5
    cross = lambda a: spec(a[:, 0]) * np.conj(spec(a[:, 1]))
    c = cross(y)
    phase = (np.abs(c) * np.abs(np.angle(cross(z) * c.conj()))).sum(1) / abs(c).sum(
        1
    ).clip(1.0e-24)
    rmse = np.sqrt(((x - t) ** 2).mean(1))
    geom, rank = shape_stats(z, y)
    return dict(
        rel=rel(x, t),
        upper=rel(z[:, 0], y[:, 0]),
        deep=rel(z[:, 1], y[:, 1]),
        mae=abs(x - t).mean(1),
        rmse=rmse,
        nrmse=rmse / np.ptp(t, axis=1).clip(1e-12),
        corr=correlation(x, t),
        peak=abs(abs(x).max(1) / abs(t).max(1) - 1),
        latency=abs(peak(x) - peak(t)),
        power=abs(power(x) / power(t) - 1),
        dom_hz=abs(freq(x) - freq(t)),
        xphase=phase,
        xlayer=abs(correlation(z[:, 0], z[:, 1]) - correlation(y[:, 0], y[:, 1])),
        velocity=rel(np.diff(x), np.diff(t)),
        cka=geom,
        rank_error=rank,
        early=rel(x[:, :40], t[:, :40]),
        late=rel(x[:, 40:], t[:, 40:]),
    )


def fine(s, i, v):
    file = target(i, v) if v in SMALL or v == "support" else path(s, i, 40, v)
    with np.load(file) as f:
        np.testing.assert_array_equal(f["p"], vector(s, i, v))
        assert int(f["n"]) == 40
        return f["y"]


def read(s, v="base", n=None, models=None, extra=()):
    start = 128 if s == "val" else 0
    if n is None:
        n = (
            (32 if v in SMALL else 64)
            if v != "base"
            else (128 if s == "val" else SETS[s])
        )
    assert n % SIZE == 0
    ps = []
    zs = {}
    custom = {}
    for i in range(start, start + n, SIZE):
        with np.load(dest((s, i, v))) as f:
            assert str(f["lock"]) == signature()
            ps.append(f["p"])
            labels = models if models is not None else f["models"].tolist()
            for k in labels:
                zs.setdefault(k, []).append(f[k])
            for k in extra:
                custom.setdefault(k, []).append(f[k])
    p = np.concatenate(ps)
    np.testing.assert_array_equal(
        p, np.array([vector(s, i, v) for i in range(start, start + n)])
    )
    z = {k: np.concatenate(a, axis=1).astype(float) for k, a in zs.items()}
    y = np.stack([fine(s, i, v) for i in range(start, start + n)])
    return p, y, z, {k: np.concatenate(a) for k, a in custom.items()}


def effects(z, y):
    """Paired changes, energy-weighted across schedules, with ratio bootstrap."""
    err = squared(z - y)
    ref = squared(y)
    hat = squared(z)
    den = ref.sum()
    rms = (hat.mean() / np.prod(z.shape[1:])) ** 0.5
    row = dict(
        rms=rms,
        true_rms=(ref.mean() / np.prod(y.shape[1:])) ** 0.5,
        rel=None,
        ratio=None,
        cosine=None,
        skill=None,
        low=None,
        high=None,
        positive=None,
    )
    if den < 1.0e-20:
        return row
    w = weights(len(z))
    dist = (w @ err) / (w @ ref).clip(1e-30)
    l, h = limits(np.sqrt(dist))
    dot = (z * y).reshape(len(y), -1).sum(1)
    row.update(
        rel=np.sqrt(err.sum() / den),
        ratio=np.sqrt(hat.sum() / den),
        skill=1 - err.sum() / den,
        cosine=dot.sum() / np.sqrt(hat.sum() * den) if hat.sum() > 1e-20 else None,
        low=l,
        high=h,
        positive=(dot > 0).mean(),
    )
    return row


def spike_trajectory(z):
    t = np.zeros((24, 64))
    count = np.zeros(24, "i")
    for j in range(24):
        a = z["times"][(z["gids"] == j) & (z["times"] < 80.0)]
        t[j, : len(a)] = a
        count[j] = len(a)
    return t, count
