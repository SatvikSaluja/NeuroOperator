"""Descriptive checks of locked outputs. No model fitting or decision changes."""

import json
import pandas as pd
import numpy as np
from library import P
from intervals import ci
from metrics import write


def mouse():
    enrolled = json.loads((P / "sources.json").read_text())
    prior = json.loads((P.parent / "phase15/sources.json").read_text())
    assert len(enrolled) == len(set(r["donor"] for r in enrolled)) == 64
    for field in ["donor", "cell", "file"]:
        assert not set(r[field] for r in enrolled).intersection(
            r.get(field) for r in prior
        )
    eligible = {r["donor"]: r for r in enrolled if r["eligible"]}
    f = pd.read_csv(P / "mouse.csv")
    assert set(f.i) == set(eligible)
    assert len(f) == len(eligible) * 2 * 4 * 9
    for i, d in f.groupby("i"):
        order = eligible[i]["order"]
        assert len(set(order)) == len(order)
        assert set(d.cell) == {eligible[i]["cell"]}
        assert set(d.protocol) == set(order[-2:])
        for used in d.selected.unique():
            picks = used.split()
            assert len(set(picks)) == len(picks) == 3 and set(picks) <= set(order[:-2])
        assert d.groupby(["arm", "seed"]).selected.nunique().eq(1).all()
        assert not d.duplicated(["protocol", "arm", "model", "seed"]).any()
    rows = []
    for group, g in [
        ("all", f),
        ("silent", f[f.spike == 0]),
        ("spiking", f[f.spike == 1]),
    ]:
        for (arm, model), m in g.groupby(["arm", "model"]):
            row = dict(
                group=group,
                arm=arm,
                model=model,
                donors=m.i.nunique(),
                sweeps=len(m.drop_duplicates(["i", "protocol"])),
                predictions=len(m),
            )
            for col in ["rmse", "rel", "f1_1", "f1_0.5"]:
                row[col] = m.groupby("i")[col].mean().mean()
                row[col + "_undefined"] = int(m[col].isna().sum())
            rows.append(row)
    write(P / "mouse_audit.csv", rows)


def rank():
    rows = []
    for system in ("lv", "heat", "hh", "hnn"):
        file = P / f"crossfit-{system}.csv"
        if not file.exists():
            continue
        g = pd.read_csv(file)
        assert len(g) == 128 and set(g.i) == set(range(192, 320))
        diff, lo, hi = ci(g.both - g.wave)
        rows.append(
            dict(
                system=system,
                n=len(g),
                wave=g.wave.mean(),
                joint=g.both.mean(),
                difference=diff,
                lo=lo,
                hi=hi,
            )
        )
    if rows:
        write(P / "incremental.csv", rows)


if __name__ == "__main__":
    rank()
    if (P / "mouse_diff.csv").exists():
        mouse()
