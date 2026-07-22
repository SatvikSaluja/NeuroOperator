"""Translation-adapted reduced order regression. Two moving frames, smooth blend."""

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist


def warp(y, shift, dt=0.5):
    i, c, t = np.indices(y.shape)
    return map_coordinates(
        y, [i, c, t + shift[:, None, None] / dt], order=3, mode="nearest"
    )


def features(p):
    a, b, t, d = p[:, :4].T
    return np.c_[a, b, (d - t) / 10, (t - 26) / 20]


class Aligned:
    def __init__(self, p, y, length=0.22, ridge=0.01):
        self.x = features(p)
        self.length = length
        gram = self.kernel(p)
        self.w = []
        for j, ref in [(2, 26), (3, 52)]:
            v = warp(y, p[:, j] - ref).reshape(len(p), -1)
            self.w.append(solve(gram + ridge * np.eye(len(p)), v, assume_a="pos"))

    def kernel(self, p):
        dist = cdist(features(p), self.x) / self.length
        return (1 + dist) * np.exp(-dist) + 1

    def __call__(self, p):
        weights = self.kernel(p)
        t = np.arange(160) * 0.5
        frac = np.clip((t - p[:, 3, None] + 4) / 8, 0, 1)[:, None]
        return sum(
            f * warp((weights @ w).reshape(len(p), 2, 160), ref - p[:, j])
            for (j, ref, f), w in zip([(2, 26, 1 - frac), (3, 52, frac)], self.w)
        )


if __name__ == "__main__":
    from study import arrays, metrics, read

    p, y = arrays("A", 256)
    vp, vy = read("fixedval")
    for width in [0.06, 0.16, 0.4, 0.8]:
        z = Aligned(p, y, width)(vp)
        print(width, metrics(z[:, :, ::2], vy[:, :, ::2])["rel"].mean())
