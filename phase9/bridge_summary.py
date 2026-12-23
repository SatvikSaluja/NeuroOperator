from windows9 import P, write, guard
import csv, numpy as np
from collections import defaultdict

guard()


def read(name):
    return list(csv.DictReader(open(P / (name + ".csv"))))


def mean(a):
    x = np.array(list(a), float)
    return np.nanmean(x) if np.isfinite(x).any() else np.nan


def aggregate(rows, keys):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in keys)].append(r)
    for key, group in sorted(by.items()):
        yield dict(zip(keys, key)), group


fields = ["mV", "relative", "F1"]
for name, cols in [
    ("conditional", ["budget", "model"]),
    ("transfer", ["protocol", "arm"]),
    ("diagnostics", ["bin", "arm"]),
]:
    rows = read(name)
    out = []
    for key, group in aggregate(rows, ["group"] + cols):
        cell = [
            {k: mean(r[k] for r in q) for k in fields}
            for _, q in aggregate(group, ["cell"])
        ]
        out.append(
            dict(
                **key,
                cells=len(cell),
                undefined_F1=sum(not np.isfinite(r["F1"]) for r in cell),
                **{k: mean(r[k] for r in cell) for k in fields},
                silent_cells=sum(
                    all(float(r["obs"]) == 0 for r in q)
                    for _, q in aggregate(group, ["cell"])
                ),
                traces_seed_sum=sum(int(r["n"]) for r in group),
            )
        )
    write(name + "_summary", out)
rows = read("transfer")
ref = {(r["protocol"], r["cell"], r["seed"]): r for r in rows if r["arm"] == "baseline"}
old = {
    (r["protocol"], r["cell"], r["seed"]): r
    for r in read("scores")
    if r["window"] == "full" and r["arm"] == "frozen"
}
assert old.keys() == ref.keys()
for idx in ref:
    for k in fields:
        assert old[idx][k] == ref[idx][k]
out = []
for key, g in aggregate(
    [r for r in rows if r["arm"] != "baseline"], ["group", "protocol", "arm"]
):
    for k in fields:
        diffs = [
            mean(
                float(r[k]) - float(ref[r["protocol"], r["cell"], r["seed"]][k])
                for r in q
            )
            for _, q in aggregate(g, ["cell"])
        ]
        out.append(
            dict(
                **key,
                metric=k,
                paired_cells=int(np.isfinite(diffs).sum()),
                delta=mean(diffs),
            )
        )
write("transfer_pairs", out)
