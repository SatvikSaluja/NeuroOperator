"""Descriptive joint checks on saved development means. Never chooses settings."""

import csv
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
n = int(sys.argv[1])
assert n in (4, 32)
with (root / f"means{n}.csv").open() as f:
    means = list(csv.DictReader(f))
with (root / f"raw{n}.csv").open() as f:
    runs = list(csv.DictReader(f))
out = []
for noise in ("0", "1"):
    g = [r for r in means if r["noise"] == noise]
    assert len(g) == 45

    def arm(method):
        return next(r for r in g if r["method"] == method)

    legacy = arm("legacy")
    center = arm("center")
    assert float(legacy["fit_calls"]) == 8
    for row in g:
        if row["method"] == "legacy":
            continue

        def diff(col, base):
            return float(row[col]) - float(base[col])

        out.append(
            dict(
                profiles=n,
                noise=noise,
                method=row["method"],
                lam=row["lam"],
                fit_calls=row["fit_calls"],
                mae_vs_center=diff("mae", center),
                weak_vs_center=diff("weak", center),
                mae_vs_legacy=diff("mae", legacy),
                rmse_vs_legacy=diff("rmse", legacy),
                beats_legacy_means=int(
                    diff("mae", legacy) < 0 and diff("rmse", legacy) <= 0
                ),
            )
        )
    group = [r for r in runs if r["noise"] == noise]
    assert len(group) == n * 49
    assert sum(int(r["score_calls"]) for r in group) == n * 147
    assert (
        sum(
            int(r["fit_calls"])
            for r in group
            if r["method"] not in ("bounded", "legacy") or r["stage"] == "4"
        )
        == 96 * n
    )
    print(
        noise,
        "joint improvements",
        sum(r["beats_legacy_means"] for r in out if r["noise"] == noise),
        "of 44",
    )
path = root / f"joint{n}.csv"
with path.with_suffix(".tmp").open("w") as f:
    w = csv.DictWriter(f, fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
path.with_suffix(".tmp").replace(path)
