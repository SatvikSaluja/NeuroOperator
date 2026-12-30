"""Count contrasts, keeping the profile, noise and permutation dependence explicit."""

from pathlib import Path
import csv

root = Path(__file__).resolve().parent
with (root / "masked_diff.csv").open() as f:
    data = list(csv.DictReader(f))
assert len(data) == 156
with (root / "masked_counts.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "metric",
            "contrasts",
            "negative",
            "positive",
            "upper_below_zero",
            "lower_above_zero",
            "interval_includes_zero",
        ]
    )
    for key in sorted(set(r["metric"] for r in data)):
        rows = [r for r in data if r["metric"] == key]
        assert len(rows) == 26
        w.writerow(
            [
                key,
                len(rows),
                sum(float(r["delta"]) < 0 for r in rows),
                sum(float(r["delta"]) > 0 for r in rows),
                sum(float(r["hi"]) < 0 for r in rows),
                sum(float(r["lo"]) > 0 for r in rows),
                sum(float(r["lo"]) <= 0 <= float(r["hi"]) for r in rows),
            ]
        )
