import sys, json, csv, time, os
from pathlib import Path
import numpy as np

P = Path("phase18")
C = P / "cache"
C.mkdir(exist_ok=True)


def guard():
    if (P / "STOP").exists() or time.time() >= 1800316800:
        raise SystemExit(75)
    for f in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(f.read_text()) <= 50
            and f.with_name("status").read_text().strip() == "Discharging"
        ):
            raise SystemExit(75)


def save(f, **d):
    tmp = f.with_suffix(".tmp")
    with tmp.open("wb") as g:
        np.savez_compressed(g, **d)
    tmp.replace(f)


def write(f, rows):
    tmp = f.with_suffix(".tmp")
    with tmp.open("w") as g:
        w = csv.DictWriter(
            g, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    tmp.replace(f)


def panel():
    for folder in ["phase15", "phase16"]:
        for r in json.load(open(folder + "/sources.json")):
            yield folder, r


def cells(group="phase16"):
    assert (C / "QC_PASS").exists()
    source = (
        ((group, v) for v in json.load(open(P / f"{group}_sources.json")))
        if group in ["fresh", "historical", "shift"]
        else panel()
    )
    for folder, r in source:
        if folder != group or not r["eligible"]:
            continue
        guard()
        with np.load(C / f"cell{r['cell']}.npz") as z:
            yield r, dict(z)


def spikes(y):
    return np.flatnonzero((y[1:] >= 0) & (y[:-1] < 0)) + 1
