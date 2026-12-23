"""Fail closed on missing, duplicate or unexpected audit results."""

import csv
from pathlib import Path


def load(name):
    with (Path("integrity") / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def expect(rows, fields):
    for r in rows:
        for k in fields.split():
            require(float(r[k]) == 0, (k, r))


historical = load("historical")
require(len(historical) == 95, len(historical))
expect(historical, "all_params gains_times")
for row in historical:
    require(int(row["seed"]) == int(row["stage"].endswith("-fixed")), row)
    if row["stage"] != "P5-queue":
        expect([row], "response")
queue = load("queue")
expect(queue, "missing_40_base mismatched")
require(sum(int(r["planned"]) for r in queue) == 11232, "Phase 5 cohort size")
cell = load("cell")
require(len(cell) == 55, "cell comparison count")
expect(cell, "gains drive joint_input response")
models = load("models")
require(len(models) == 12, "model comparison count")
for r in models:
    require(
        int(r["traces"]) == 512
        and float(r["prediction_difference_mV"]) <= 1e-5
        and float(r["prefix_difference_mV"]) <= 1e-5
        and r["masked_target"] == r["external_target_swap"] == "pass",
        r,
    )
recordings = load("recordings")
require(
    len(recordings) == 70 and sum(int(r["pairs"]) for r in recordings) == 3028,
    "outside coverage",
)
expect(recordings, "clock_mismatch duplicate_windows rounded_overlap")
for r in recordings:
    require(int(r["flat"]) == int(r["cell"] == "613333217"), r)
    require(
        int(r["clock_unknown"])
        == (int(r["pairs"]) if r["group"].startswith("DANDI") else 0),
        r,
    )
print(
    "Archive checks passed with the documented fixed seeds, one flat window and absent DANDI clocks."
)
