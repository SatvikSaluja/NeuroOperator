"""Local archive integrity audit. No fitting, no inferred replacement data."""

from pathlib import Path
import itertools, json, csv, hashlib, sys

sys.path.insert(0, "phase6")
from base import stimulus, np, guard

P = Path("integrity")


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8")).digest()


def write(name, rows):
    with (P / name).open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


rows = []


def compare(stage, pools, keys):
    for (a, x), (b, y) in itertools.combinations(pools.items(), 2):
        assert x and y
        row = dict(stage=stage, first=a, second=b, n1=len(x), n2=len(y))
        for j, key in enumerate(keys):
            row[key] = len({v[j] for v in x} & {v[j] for v in y})
        rows.append(row)


for stage, path, names in [
    ("P1", "data", "train val cal id timing double extra"),
    ("P1-fixed", "data", "fixedtrain fixedval fixedcal fixedid"),
    ("P2", "phase2/sim", "grow valid cal test fresh late high double"),
    ("P2-fixed", "phase2/sim", "det Avalid Acal Atest"),
    ("P3", "phase3/data", "lowfit lowval lownew"),
    ("P4", "phase4/data", "fastfit fastval fast"),
]:
    pools = {}
    for name in names.split():
        group = []
        for f in sorted(Path(path).glob(name + "_*.npz")):
            with np.load(f) as d:
                p = d["params" if stage.startswith("P1") else "p"]
                group.append((digest(p), digest(p[:4]), p[4], digest(d["y"])))
        pools[name] = group
    compare(stage, pools, ["all_params", "gains_times", "seed", "response"])
q = json.load(open("phase5/SIMULATION_QUEUE.json"))["schedules"]
pools = {}
audit = []
for name, plans in q.items():
    group = []
    missing = 0
    mismatch = 0
    for i, plan in enumerate(plans):
        if i % 200 == 0:
            guard()
        f = Path(f"phase5/store/v1/{name}/{i:05}-40-base.npz")
        if f.exists():
            with np.load(f) as d:
                mismatch += int(not np.allclose(d["p"], plan, rtol=0, atol=1e-7))
        else:
            missing += 1
        group.append((digest(plan), digest(plan[:4]), plan[4], None))
    audit.append(
        dict(
            split=name, planned=len(plans), missing_40_base=missing, mismatched=mismatch
        )
    )
    pools[name] = group
compare("P5-queue", pools, ["all_params", "gains_times", "seed"])
write("queue.csv", audit)
write("historical.csv", rows)
rows = []
pools = {}


def item(x, p, y):
    return (digest(p), digest(x), digest(np.r_[x.ravel(), p]), digest(y))


for name, n in [
    ("train", 512),
    ("validation", 96),
    ("calibration", 96),
    ("test", 128),
    ("pair", 1536),
]:
    group = []
    for i in range(n):
        folder = "scale-v1" if name == "pair" else "cells-v1"
        with np.load(f"phase6/{folder}/data/{name}-{i:04}.npz") as a:
            x = a["x"][0]
            if name == "pair":
                x = x + a["standard_in"][0]
            group.append(
                item(x, a["p"][0], a["standard" if name == "pair" else "y"][0])
            )
    pools["P6-" + name] = group
for prefix, start, n, split, base in [
    ("L5train", 0, 64, "train", 0),
    ("L5test", 0, 24, "test", 0),
    ("replica", 0, 96, "test", 8100000),
    ("depth", 0, 448, "train", 8200000),
    ("depth", 448, 128, "test", 8300000),
    ("long9", 448, 128, "test", 8400000),
]:
    group = []
    for i in range(n):
        with np.load(f"phase8/cache/{prefix}{i + start}.npz") as d:
            inputs = [stimulus(split, base + i * 4 + j, 0) for j in range(4)]
            np.testing.assert_array_equal(inputs[0][1], d["p"])
            np.testing.assert_array_equal(np.stack([u[0] for u in inputs]), d["x"])
            assert np.isfinite(d["y"]).all()
            group.extend(item(x, d["p"], y) for x, y in zip(d["x"], d["y"]))
    pools[prefix + "-" + split] = group
compare("cell", pools, ["gains", "drive", "joint_input", "response"])
write("cell.csv", rows)
