"""Split forecast with packaged Phase 19 weights. Run from the repository root."""

import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from window import window_decode

sys.path.insert(0, "phase19")
from learn import Model, event, SEEDS, t, features


@lru_cache(None)
def frozen(arm, seed):
    net = Model(24)
    file = Path("phase19/weights") / f"{arm}-96-96-24-300-0-{seed}.pt"
    net.load_state_dict(t.load(file, map_location="cpu", weights_only=True)["net"])
    return net.eval()


@t.no_grad()
def forecast(fit_nA, fit_mV, current_nA, prestep_mV):
    """Predict mean voltage and separate likely event bins. Query onset = bin 16."""
    a, y, pre = [
        np.asarray(array, dtype=float) for array in [fit_nA, fit_mV, prestep_mV]
    ]
    if a.shape != (3,) or y.shape != (3, 128) or pre.shape != (15,):
        raise ValueError("Expected 3 currents, 3×128 voltages and 15 prestep samples")
    if (
        not np.isfinite(np.r_[a, y.ravel(), pre, current_nA]).all()
        or min(a) <= 0
        or current_nA <= 0
    ):
        raise ValueError(
            "Only finite measurements and positive current steps supported"
        )
    b = pre.mean()
    x = t.Tensor(features(a, y, float(current_nA), b)[0][None])
    volts = []
    prs = []
    counts = []
    density = []
    for seed in SEEDS:
        volts.append(frozen("mse", seed)(x)[0][0].numpy() * 20 + b)
        l, c, m, _ = event(*frozen("multi", seed)(x), "multi")
        prs.append(l.sigmoid().item())
        counts.append(c.item())
        density.append(m[0].exp().numpy())
    p = float(np.mean(prs))
    rate = float(np.mean(counts))
    k = max(1, round(rate)) if p >= 0.5 else 0
    return dict(
        voltage_mV=np.mean(volts, axis=0),
        occurrence=p,
        expected_count=rate,
        event_bins=window_decode(k, np.mean(density, axis=0)),
    )
