"""Predetermined local information design on the 128 paired training perturbations.

A distinct measurement is (channel,time). 0 denotes aggregate, 1 and 2
the two layer contributions. Compare different channel pools, without counting
the aggregate as an extra independent measurement of the two layers.
"""

import numpy as np
from common import path
from protocol import catalogue, persist, ARCHIVE
from hybrid import record

N = 128
sigma = 0.001


def fisher_choice(J, channels, slots=14):
    assert J.shape == (N, 2, 2, 80)
    dz = np.concatenate([J.sum(2, keepdims=True), J], axis=2)
    ids = [(c, t) for c in channels for t in range(8, 80)]
    h = dz[:, :, *zip(*ids)].transpose(0, 2, 1) / sigma
    H = h[:, :, :, None] * h[:, :, None, :]
    init = 12 / 0.8**2
    F = np.tile(np.eye(2) * init, (N, 1, 1))
    valid = np.ones(len(ids), bool)
    chosen = []
    gain = []
    for _ in range(slots):
        A = F[:, None] + H
        score = np.log(A[:, :, 0, 0] * A[:, :, 1, 1] - A[:, :, 0, 1] ** 2).mean(0)
        assert np.isfinite(score).all()
        j = np.argmax(np.where(valid, score, -np.inf))
        chosen.append(ids[j])
        valid[j] = False
        gain.append(float(score[j] - 2 * np.log(init)))
        F = F + H[:, j]
    return [list(pair) for pair in chosen], gain


def interventions():
    from predict5 import predict

    train = catalogue()["D20net"]
    y = {k: [] for k in ("HNN", "D20", "D20net")}
    for v in ("a+", "a-", "b+", "b-"):
        x = []
        r = []
        for i in range(N):
            with (
                np.load(record("train", i, 20, "deliver3", v)) as z,
                np.load(path("train", i, 40, v)) as f,
            ):
                np.testing.assert_array_equal(z["p"], f["p"])
                x.append(dict(z))
                r.append(f["y"])
        y["HNN"].append(np.stack(r))
        y["D20"].append(np.stack([z["y"] for z in x]))
        y["D20net"].append(predict(train, x).mean(0, dtype=np.float64))
    return {
        name: (np.stack(ys[::2], 1) - np.stack(ys[1::2], 1)) / 0.08
        for name, ys in y.items()
    }


def main():
    pool = np.random.default_rng(222077)
    ag = lambda t: [[0, int(j)] for j in t]
    plans = {
        "uniform": ag(range(20, 76, 4)),
        "uniform28": ag(range(20, 76, 2)),
        "early": ag(range(20, 34)),
        "late": ag(range(48, 62)),
        "wide": ag(np.rint(np.linspace(8, 79, 14))),
        "paired_layers": [[j, t] for t in range(20, 76, 8) for j in [1, 2]],
    }
    for j in range(16):
        plans[f"random{j}"] = ag(
            sorted(pool.choice(np.arange(8, 80), 14, replace=False))
        )
    diagnostics = {}
    for method, J in interventions().items():
        assert (J[:, 1, 0] == 0).all()
        for group, channels in [("agg", [0]), ("layer", [1, 2])]:
            key = method + "_" + group
            plans[key], diagnostics[key] = fisher_choice(J, channels)
            print(key, round(diagnostics[key][-1], 3), plans[key][:5])
    for k, pairs in plans.items():
        assert (
            len(set(tuple(p) for p in pairs))
            == len(pairs)
            == (28 if k == "uniform28" else 14)
        )
    persist(
        ARCHIVE / "measurements.json",
        dict(plans=plans, delta_logdet=diagnostics, n=N, sigma=sigma),
    )


if __name__ == "__main__":
    main()
