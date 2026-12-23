"""Causal GRU feedback with one state advance per block, no oracle spikes."""

import numpy as np
import torch
from base import D, T, cfg, kernel
from fit import features

from evaluate import crossings, forecast


@torch.no_grad()
def integrate(ms, raw, p, verify=False, audit=None):
    x = raw.copy()
    b, n = x.shape[:2]
    assert n % 2 == 0
    z = features(
        x.reshape(-1, 3, T), p.reshape(-1, 4), dtype=next(ms[0].parameters()).dtype
    ).reshape(b, n, 8, T)
    h = [None, None]
    impulse = kernel(np.eye(1, T)[0])
    y = np.empty((b, n, T))
    for t in range(0, T, D):
        for j, m in enumerate(ms):
            a = z[:, j::2, :, t : t + D].reshape(-1, 8, D)
            v, h[j] = m.blocks(m.lift(a).transpose(1, 2), h[j])
            y[:, j::2, t : t + D] = (
                (30 * m.read(v.transpose(1, 2)) - 65).reshape(b, n // 2, D).numpy()
            )
        if t + D >= T:
            break
        spikes = crossings(y[:, :, max(t - 1, 0) : t + D])[:, :, -D:]
        for u, j, k in zip(*np.where(spikes)):
            l = (j + 1) % n
            ch = 1 + j % 2
            start = t + D + k
            g = cfg["coupling"][j % 2]
            x[u, l, ch, start] += g
            z[u, l, ch, start:] += torch.tensor(
                impulse[: T - start] * (50 * p[u, l, j % 2] * g), dtype=z.dtype
            )
    if verify:
        np.testing.assert_array_equal(x[:, :, 0], raw[:, :, 0])
        for j in range(n):
            prior = (j - 1) % n
            expected = raw[:, j, 1:].copy()
            expected[:, prior % 2, D:] += (
                crossings(y[:, prior, :-D]) * cfg["coupling"][prior % 2]
            )
            np.testing.assert_array_equal(x[:, j, 1:], expected)
            replay = forecast(ms[j % 2], x[:, j], p[:, j])
            if audit is not None:
                audit.append(float(np.max(np.abs(y[:, j] - replay))))
                np.testing.assert_array_equal(crossings(y[:, j]), crossings(replay))
                np.testing.assert_allclose(y[:, j], replay, atol=0.01, rtol=0)
            else:
                np.testing.assert_allclose(y[:, j], replay, atol=0.003, rtol=0)
    return y
