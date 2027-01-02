"""Decision rules and diagnostics for the uniform, row-major 7 by 7 prior."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from posterior import GAINS, LEVELS


def metrics(logp, target):
    if logp.shape != (len(target), 49) or not np.isfinite(logp).all():
        raise ValueError("Invalid candidate log probabilities")
    np.testing.assert_allclose(logsumexp(logp, axis=1), 0, atol=1e-7)
    w = np.exp(logp)
    mean = w @ GAINS
    grid = w.reshape(-1, 7, 7)
    median = np.stack(
        [LEVELS[(grid.sum(axis=a).cumsum(1) >= 0.5).argmax(1)] for a in (1, 2)], axis=1
    )
    diff = mean - GAINS[target]
    alt = median - GAINS[target]
    order = np.sort(w)[:, ::-1]
    ix = np.arange(len(w))
    selected = w >= order[ix, (order.cumsum(1) >= 0.9).argmax(1), None]
    return pd.DataFrame(
        dict(
            mae=abs(diff).mean(1),
            mse=(diff**2).mean(1),
            median_mae=abs(alt).mean(1),
            median_mse=(alt**2).mean(1),
            coverage=selected[ix, target],
            content=(w * selected).sum(1),
            nll=-logp[ix, target],
        )
    )


def summarize(frame):
    vals = frame.mae
    return dict(
        n=len(frame),
        **frame.mean().to_dict(),
        p50=vals.median(),
        p90=vals.quantile(0.9),
        p95=vals.quantile(0.95),
        p99=vals.quantile(0.99),
        worst1=vals.nlargest(int(np.ceil(0.01 * len(frame)))).mean(),
        worst5=vals.nlargest(int(np.ceil(0.05 * len(frame)))).mean(),
        above_025=(vals > 0.025 + 1e-8).mean(),
        above_050=(vals > 0.05 + 1e-8).mean(),
    )
