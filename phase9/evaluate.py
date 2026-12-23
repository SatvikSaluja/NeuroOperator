"""Inference only. Apply the locked 2400-update models without recalibration."""

import sys, csv

sys.path[:0] = ["phase6", "phase7"]
from common import features, metrics, np, torch, Net
from windows9 import P, C, write, guard

weights = torch.load("phase8/l5_weights.pt", weights_only=True)
seeds = list(weights)
assert seeds == [11, 29, 67]


def frozen_predictions(x, models=weights):
    """Current-only interface. No recorded voltage, even at baseline."""
    inputs = np.zeros((len(x), 3, 128))
    inputs[:, 0] = x
    u = features(inputs, np.ones((len(x), 4)))
    for s, state in models.items():
        model = Net("gru", 24).eval()
        model.load_state_dict(
            {k: v for k, v in state.items() if k in model.state_dict()}
        )
        with torch.no_grad():
            h = model.blocks(model.lift(u).transpose(1, 2))[0]
            v = model.read(h.transpose(1, 2)).squeeze(1).numpy() * 30 - 65
        yield s, v


def responses(x, y, models=weights):
    """Voltage only enters the explicitly labelled comparators."""
    rest = np.broadcast_to(y[:, :16].mean(1, keepdims=True), y.shape)
    yield "rest", 0, rest
    yield "fixed", 0, np.full_like(y, -65)
    for s, v in frozen_predictions(x, models):
        yield "frozen", s, v
        yield "offset", s, v + rest + 65


def calibration(cell, amp, count):
    levels = np.unique(amp)
    if len(levels) < 8:
        return []
    y = np.array([count[amp == a].mean() for a in levels])
    train, test = levels[::2], levels[1::2]
    obs = y[1::2]
    pred = np.interp(test, train, y[::2])
    return [
        dict(
            **cell,
            pA=u,
            count=z,
            interpolate=p,
            constant=y[::2].mean(),
            zero=0,
            extrapolated=int(u > train[-1]),
        )
        for u, z, p in zip(test, obs, pred)
    ]


if __name__ == "__main__":
    scores = []
    curves = []
    for r in csv.DictReader(open(P / "cells.csv")):
        guard()
        if int(r["used"]) == 0:
            continue
        cell = {k: r[k] for k in ("group", "donor", "cell")}
        with np.load(C / (r["cell"] + ".npz")) as d:
            y, x, tag = d["y"], d["x"], d["tag"]
            step = tag == "Long Square"
            curves.extend(calibration(cell, d["amp"][step], d["count"][step]))
            vs = {}
            for arm, s, v in responses(x, y):
                vs[f"{arm}{s}"] = v
                for protocol in np.unique(tag):
                    idx = tag == protocol
                    for start in (0, 16):
                        a = metrics(v[idx], y[idx], start)
                        if start:
                            b = metrics(v[idx, 16:], y[idx, 16:])
                            for key in ("mV", "relative", "constant"):
                                a[key] = b[key]
                        scores.append(
                            dict(
                                **cell,
                                protocol=protocol,
                                arm=arm,
                                seed=s,
                                window="post" if start else "full",
                                n=int(idx.sum()),
                                **{
                                    k: a[k]
                                    for k in [
                                        "mV",
                                        "relative",
                                        "constant",
                                        "obs",
                                        "pred",
                                        "F1",
                                        "countMAE",
                                    ]
                                },
                            )
                        )
            np.savez_compressed(C / (r["cell"] + "-pred.npz"), **vs)
    write("scores", scores)
    write("counts", curves)
