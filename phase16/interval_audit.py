"""Compare the archived point estimates against the corrected intervals."""

import csv, io, subprocess
from pathlib import Path
import math

root = Path("phase16")


def same(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), abs_tol=1e-13, rel_tol=1e-12)
    except ValueError:
        return False


def audit(path):
    old = subprocess.check_output(["git", "show", f"7cc006c:{path}"], text=True)
    a = list(csv.DictReader(io.StringIO(old)))
    with path.open() as stream:
        b = list(csv.DictReader(stream))
    assert len(a) == len(b) and a[0].keys() == b[0].keys(), path
    changed = interval = 0
    for before, after in zip(a, b):
        changed += any(
            not same(before[k], after[k]) for k in before if k not in ["lo", "hi"]
        )
        interval += any(not same(before[k], after[k]) for k in ("lo", "hi"))
    return path.name, len(a), changed, interval


if __name__ == "__main__":
    names = [
        f"{table}-{system}"
        for table in ("ceiling", "budgetdiff", "paired")
        for system in ("heat", "hh", "lv")
    ] + ["hh-diff", "hh-selection"]
    rows = [audit(root / (name + ".csv")) for name in names]
    with (root / "interval_audit.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["file", "rows", "changed_noninterval_rows", "changed_intervals"])
        w.writerows(rows)
    assert not sum(row[2] for row in rows), rows
