from pathlib import Path

import numpy as np


def sample(k, i):
    path = Path(f"phase2/sim/{k}_{i}.npz")
    with np.load(path if path.exists() else f"data/{k}_{i}.npz") as f:
        return f["y"][:, :320:4].sum(0)


def ci(a):
    return np.quantile(
        np.random.default_rng(33).choice(a, (3000, len(a))).mean(1), [0.025, 0.975]
    )


if __name__ == "__main__":
    for i in range(3):
        np.testing.assert_array_equal(sample("check", i), sample("id", i))
    y = np.array(
        [
            [sample(k, i) for i in range(24)]
            for k in ("id", "cross01", "cross10", "seed")
        ]
    )
    a, b, c, d = y
    # Squared orthogonal contrasts, with finite-level interaction correction.
    power = lambda x: np.mean(x * x, 1)
    inter = power(a - b - c + d) / 4
    prox = power(a + b - c - d) / 8 - inter / 2
    dist = power(a - b + c - d) / 8 - inter / 2
    print("two-factor variance", [(v.mean(), ci(v)) for v in [prox, dist, inter]])
    print(
        "fractions",
        np.array([v.mean() for v in [prox, dist, inter]])
        / np.mean(prox + dist + inter),
    )
    print("pre-distal difference before 23ms", np.max(abs(a[:, :23] - b[:, :23])))
    Y = np.array(
        [
            [sample(k, i) for i in range(48)]
            for k in ["id", "seed"] + ["rep" + str(j) for j in range(6)]
        ]
    )
    P = np.load("out/pred.npz")["fno_id"].mean(0).sum(1)
    v = Y.var(0, ddof=1).mean(1)
    err = ((Y - P) ** 2).mean((0, 2))
    denom = (Y**2).mean()
    print(
        "pooled noise,RMS floor,model MSE,excess and case CI",
        v.mean() / denom,
        np.sqrt(v.mean() / denom),
        err.mean() / denom,
        (err - v).mean() / denom,
        ci((err - v) / denom),
    )
    print(
        "relative case FNO",
        np.mean(np.linalg.norm(Y[0] - P, axis=1) / np.linalg.norm(Y[0], axis=1)),
    )
    F = np.load("out/fixed.npz")
    print(
        "fixed",
        np.mean(
            np.linalg.norm((F["truth"] - F["fno"]).sum(1), axis=1)
            / np.linalg.norm(F["truth"].sum(1), axis=1)
        ),
    )
    print(
        "pilot median",
        np.median(
            [np.load(p)["seconds"] for p in Path("phase2/sim").glob("cross*.npz")]
        ),
    )
