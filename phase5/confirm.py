"""Release independent confirmation for the finished comparisons while secondary fits run."""

import sys
import numpy as np
from common import path
from protocol import MAIN, ARCHIVE, persist, catalogue, file, sha
from stats5 import write, ci, rel
from hybrid import record
from adapt_data import file as adaptive_file
from predict5 import predict, restore

keys = [
    "C20",
    "linear",
    "P3",
    "P4",
    "C20cell",
    "D20",
    "D20net",
    "mid8",
    "mid8net",
    "tight8",
    "p54",
    "p54net",
    "p57net",
]
methods = {k: catalogue()[k] for k in keys}


def commit():
    paths = {}
    for m in methods.values():
        for key in m["models"]:
            restore(key)
            paths[key] = sha(file(key, m["kind"]))
    persist(
        ARCHIVE / "confirmation_lock.json",
        dict(arms=methods, sha=paths, comparisons=MAIN),
    )


def evaluate():
    assert (ARCHIVE / "confirmation_lock.json").exists()
    commit()
    rows = []
    out = {}
    ids = range(128, 256)
    truth = np.stack([np.load(path("val", i, 40))["y"] for i in ids])
    for source in dict.fromkeys(m["source"] for m in methods.values()):
        seq = []
        for i in ids:
            name = (
                path("val", i, 20)
                if source == "C20"
                else record("val", i, 20, "deliver3")
                if source == "D20"
                else adaptive_file("val", i, source)
            )
            with np.load(name) as f:
                seq.append(dict(f))
        for key, m in methods.items():
            if m["source"] != source:
                continue
            y = predict(m, seq).mean(0, dtype=np.float64)
            e = rel(y.sum(1), truth.sum(1))
            out[key] = e
            lo, hi = ci(e)
            rows.append(
                dict(
                    method=key,
                    n=len(e),
                    mean=e.mean(),
                    low=lo,
                    high=hi,
                    median=np.median(e),
                    worst=e.max(),
                )
            )
            print(key, *np.round([e.mean(), lo, hi, e.max()], 6))
    write("confirmation.csv", rows)
    pairs = []
    for a, b in MAIN + [("p54net", "p54")]:
        d = out[a] - out[b]
        l, h = ci(d)
        pairs.append(dict(candidate=a, control=b, mean=d.mean(), low=l, high=h))
        print(a, b, *np.round([d.mean(), l, h], 6))
    write("confirmation_differences.csv", pairs)


if __name__ == "__main__":
    if "--register" in sys.argv:
        commit()
    else:
        evaluate()
