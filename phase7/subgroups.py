from circuits import energy
from common import np, C, P, csv, write, seeds
from screen import archive, load, result

a = load("stress-v1", "test-16-4.0-frozen")
y = archive("stress-v1", "test16", 64)["4.0"]
labels = []
for i in range(64):
    d = energy(i, a[:, i], y[i])
    labels.append(
        "unmatched"
        if d["missed"] + d["extra"] >= 0.5
        else "shift"
        if d["shift"] >= 0.5
        else "remainder"
        if d["aligned"] + d["background"] >= 0.5
        else "mixed"
    )
rows = []
for k in ["unmatched", "shift", "remainder", "mixed"]:
    ix = np.array(labels) == k
    if ix.any():
        rows.append(result(k, a[:, ix], y[ix]))
y = np.vstack(
    [
        np.load(C / (r["cell"] + ".npz"))["y"]
        for r in csv.DictReader(open(P / "cells.csv"))
        if r["split"] == "test"
    ]
)
for k in ["scratch", "tune"]:
    a = np.stack([np.load(C / f"real-{k}-{s}.npz")["a"] for s in seeds])
    rows.append(result("Allen-" + k, a, y))
write(
    "subgroups",
    [
        {
            k: r[k]
            for k in [
                "case",
                "mV",
                "relative",
                "cut",
                "n",
                "bad",
                "caught",
                "miss",
                "false_alarm",
                "all_flag_false",
            ]
        }
        for r in rows
    ],
)
