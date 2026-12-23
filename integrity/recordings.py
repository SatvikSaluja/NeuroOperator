import sys, csv, json, hashlib
from pathlib import Path
import h5py, numpy as np

sys.path.insert(0, "phase9")
from fetch9 import P, C, sha, guard, choose


def rows(name):
    return list(csv.DictReader(open(P / (name + ".csv"))))


def source(name):
    return json.load(open(P / (name + ".json")))


primary = source("sources")
for expected, actual in zip(choose(), primary, strict=True):
    assert expected.items() <= actual.items()
sources = primary + source("temperature")
assert (
    len(sources)
    == len(set(x["sha256"] for x in sources))
    == len({str(x["donor"]) for x in sources})
    == 70
)
old = json.load(open("phase7/sources.json"))["cases"]
assert not {r["donor"] for r in old} & {r["donor"] for r in sources}
groups = rows("cells")
seen = {}
out = []
for r in sources:
    guard()
    name = r["cell"]
    path = C / (name + ".nwb")
    assert r["sha256"] == sha(path)
    d = r["group"].startswith("DANDI")
    with np.load(C / (name + ".npz")) as data, h5py.File(path) as f:
        if d:
            subject = f["general/subject/subject_id"][()]
            if isinstance(subject, bytes):
                subject = subject.decode()
            assert subject.replace("_", "-") == r["donor"].removeprefix("sub-"), (
                subject,
                r["donor"],
            )
            acq = list(f["acquisition"].values())
            lookup = {int(v.attrs["sweep_number"]): v for v in acq}
            assert len(lookup) == len(acq)
        else:
            lookup = f["acquisition/timeseries"]
        assert len(set(data["sweep"])) == len(data["x"])
        ids = set()
        missing = 0
        flat = 0
        offgrid = 0
        repeated = 0
        for k, x, y in zip(data["sweep"], data["x"], data["y"]):
            u = f["stimulus/presentation"][k]
            idx = int(u.attrs["sweep_number"]) if d else k
            assert idx not in ids
            ids.add(idx)
            v = lookup[idx]
            su, sv = [q["starting_time"] for q in [u, v]]
            assert su.attrs["rate"] == sv.attrs["rate"]
            if not np.isfinite(np.asarray(su[()]).item() + np.asarray(sv[()]).item()):
                missing += 1
            elif abs(np.asarray(su[()]).item() - np.asarray(sv[()]).item()) > 1e-8:
                offgrid += 1
            flat += int(np.ptp(y) == 0)
            h = hashlib.sha256(np.concatenate((x, y)).tobytes()).digest()
            if h in seen:
                repeated += 1
            seen[h] = name
        amps = np.unique(data["amp"][data["tag"] == "Long Square"])
        a, b = amps[::2], amps[1::2]
        overlap = np.intersect1d(np.round(a, 2), np.round(b, 2))
        out.append(
            dict(
                group=r["group"],
                cell=name,
                pairs=len(ids),
                clock_unknown=missing,
                clock_mismatch=offgrid,
                flat=flat,
                duplicate_windows=repeated,
                rounded_overlap=len(overlap),
                levels=len(amps),
                min_pA_gap=np.diff(amps).min() if len(amps) > 1 else "",
            )
        )
with open("integrity/recordings.csv", "w") as f:
    w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(out)
