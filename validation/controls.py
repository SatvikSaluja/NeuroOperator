"""Independent full-data replay of the four synthetic controls without checkpoints."""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import log_softmax
from posterior import experiment, Q, NOISE, DRIVES
from metrics import metrics, summarize
from settings import RESULTS


def run():
    labels, drives, bank = experiment()
    expected = pd.read_csv(RESULTS / "posterior.csv", dtype={"drive": str}).set_index(
        ["sigma", "model", "drive"]
    )
    for sigma in NOISE:
        scores = []
        for j, (k, d) in enumerate(zip(labels, drives)):
            # Reconstruct the acquisition schedule independently of data.observe.
            rng = np.random.default_rng([9104704, j])
            kept = np.r_[0, 10 * (np.flatnonzero(rng.random(317) >= 0.3) + 1), 3175]
            candidates = bank[d]
            y = candidates[k] + sigma * np.random.default_rng([9104705, j]).normal(
                size=len(Q)
            )
            estimated = PchipInterpolator(Q[kept], y[kept])(Q)
            estimated[kept] = y[kept]
            residual = candidates[:, kept] - y[kept]
            sparse = np.sum(residual**2, axis=1)
            dense = np.sum((candidates - y) ** 2, axis=1)
            cubic = np.sum((candidates - estimated) ** 2, axis=1)
            scores.append([sparse, sparse * len(Q) / len(kept), dense, cubic])
        logs = log_softmax(-np.array(scores) / (2 * sigma**2), axis=2)
        for i, name in enumerate(["sparse", "overweighted", "dense", "pchip"]):
            frame = metrics(logs[:, i], labels)
            for d, amp in enumerate(["all", *map(str, DRIVES)]):
                actual = pd.Series(
                    summarize(frame if d == 0 else frame[drives == d - 1])
                )
                ref = expected.loc[(sigma, name, amp)]
                np.testing.assert_allclose(
                    actual[ref.index],
                    ref,
                    rtol=1e-6,
                    atol=1e-7,
                    err_msg=f"{sigma} {name} {amp}",
                )
            print(
                f"{name}, {sigma} mV: 10,000 profiles and all drive summaries verified",
                flush=True,
            )


if __name__ == "__main__":
    run()
