"""Check the observation grid against native onsets. See SAMPLING.md."""

import csv, h5py
from collections import Counter, defaultdict
from evaluate import C, P, write, guard, responses, weights, np, torch

models = {"baseline": weights, "cosine": torch.load(P / "cosine.pt", weights_only=True)}
lookup = {(r["cell"], r["sweep"]): r for r in csv.DictReader(open(P / "sweeps.csv"))}


def events(z):
    return np.flatnonzero((z[1:] >= 0) & (z[:-1] < 0)) + 1


def compare(true, pred):
    i = j = tp = 0
    while i < len(true) and j < len(pred):
        if true[i] + 1 < pred[j]:
            i += 1
        elif pred[j] + 1 < true[i]:
            j += 1
        else:
            tp += 1
            i += 1
            j += 1
    return Counter(native=len(true), pred=len(pred), hits=tp)


stats = defaultdict(Counter)
for r in csv.DictReader(open(P / "cells.csv")):
    guard()
    key = r["cell"]
    if not int(r["used"]):
        continue
    d = r["group"].startswith("DANDI")
    with np.load(C / (key + ".npz")) as a, h5py.File(C / (key + ".nwb")) as f:
        vs = (
            {int(v.attrs["sweep_number"]): v for v in f["acquisition"].values()}
            if d
            else f["acquisition/timeseries"]
        )
        idx = a["tag"] == "Long Square"
        if not idx.any():
            continue
        y, x = a["y"][idx], a["x"][idx]
        predictions = {
            (name, s): v
            for name, states in models.items()
            for arm, s, v in responses(x, y, states)
            if arm == "frozen"
        }
        for j, k in enumerate(a["sweep"][idx]):
            row = lookup[key, k]
            t = int(row["onset"])
            rate = int(row["rate"])
            edges = np.rint(np.arange(113) * rate / 2000).astype(int)
            v = vs[int(row["index"]) if d else k]["data"][t - 1 : t + edges[-1]]
            true = events(v) * 1000 / rate
            assert np.allclose(v[edges] * (1 if d else 1000), y[j, 15:], atol=1e-4)
            peak = np.r_[v[0], np.maximum.reduceat(v[1:], edges[:-1])]
            for (arm, s), z in {
                ("endpoint", 0): y[j, 15:],
                ("binmax", 0): peak,
                **{m: p[j, 15:] for m, p in predictions.items()},
            }.items():
                stats[r["group"], arm, s].update(compare(true, events(z) * 0.5))
out = []
for (group, arm, s), r in sorted(stats.items()):
    n = r["native"] + r["pred"]
    out.append(
        dict(
            group=group,
            arm=arm,
            seed=s,
            native=r["native"],
            pred=r["pred"],
            hits=r["hits"],
            missed=r["native"] - r["hits"],
            F1=2 * r["hits"] / n if n else np.nan,
        )
    )
write("sampling", out)
