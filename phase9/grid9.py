import csv, h5py
from collections import Counter, defaultdict
from windows9 import C, P, write, guard, np


def events(v, times, cut):
    return times[np.flatnonzero((v[:-1] < cut) & (v[1:] >= cut)) + 1]


def matched(a, b):
    i = j = hits = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - 1:
            i += 1
        elif b[j] < a[i] - 1:
            j += 1
        else:
            i += 1
            j += 1
            hits += 1
    return Counter(native=len(a), sampled=len(b), hits=hits)


def row(c):
    return dict(
        **c,
        recall=c["hits"] / c["native"] if c["native"] else np.nan,
        F1=2 * c["hits"] / (c["native"] + c["sampled"])
        if c["native"] + c["sampled"]
        else np.nan,
    )


sweeps = list(csv.DictReader(open(P / "sweeps.csv")))
rows = []
pooled = defaultdict(Counter)
for r in csv.DictReader(open(P / "cells.csv")):
    guard()
    name = r["cell"]
    if r["group"].startswith("DANDI"):
        continue
    stats = defaultdict(Counter)
    with h5py.File(C / (name + ".nwb")) as f:
        for s in sweeps:
            if (
                s["cell"] != name
                or s["protocol"] != "Long Square"
                or s["status"] != "ok"
            ):
                continue
            start, rate = int(s["onset"]), int(s["rate"])
            v = (
                f["acquisition/timeseries"][s["sweep"]]["data"][
                    start - 1 : start + round(rate * 0.056)
                ].astype(float)
                * 1000
            )
            times = np.arange(len(v)) * 1000 / rate
            for cut in [-20, -10, 0]:
                ref = events(v, times, cut)
                for hz in [1000, 2000, 4000, 8000, 16000, "native"]:
                    idx = (
                        np.arange(len(v))
                        if hz == "native"
                        else np.rint(
                            np.arange(round(hz * 0.056) + 1) * rate / hz
                        ).astype(int)
                    )
                    stats[cut, hz].update(matched(ref, events(v[idx], times[idx], cut)))
    for (cut, hz), counts in stats.items():
        pooled[r["group"], cut, hz].update(counts)
        rows.append(dict(group=r["group"], cell=name, cut=cut, hz=hz, **row(counts)))
write("grid_cells", rows)
write(
    "grid_summary",
    [dict(group=g, cut=c, hz=h, **row(x)) for (g, c, h), x in pooled.items()],
)
