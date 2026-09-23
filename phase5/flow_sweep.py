"""Prespecified local projection and interpolation controls, no test access."""

import csv
import time

import numpy as np
from common import LOG, ROOT, lock, log, resources
from compare_cable import case


def sweep():
    start = time.monotonic()
    modes = [
        ("lookup", 1),
        ("fit", 1),
        ("bubble", 1),
        ("lookup", 4),
        ("fit", 4),
        ("bubble", 4),
        ("lookup", 8),
        ("bubble", 8),
    ]
    target = LOG / "local.csv"
    if target.exists():
        with target.open() as f:
            seen = {
                (int(a["i"]), a["method"], int(a["density"])) for a in csv.DictReader(f)
            }
    else:
        seen = set()
    for i in range(128):
        if (
            not resources()["workers"]
            or time.monotonic() - start > 760
            or (ROOT / "STOP").exists()
        ):
            return
        for j in np.roll(np.arange(len(modes)), i):
            m, d = modes[j]
            if (i, m, d) in seen:
                continue
            row = case("val", i, 40, method=m, density=d)
            row.update(method=m, density=d)
            with target.open("a") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
        if i in (7, 31, 127):
            with target.open() as f:
                rows = list(csv.DictReader(f))
            for m, d in modes:
                data = np.array(
                    [
                        [float(r[k]) for k in ("rel", "shift", "unmatched", "seconds")]
                        for r in rows
                        if r["method"] == m and int(r["density"]) == d
                    ]
                )
                print(
                    m,
                    d,
                    len(data),
                    *[
                        f"{s:.6g}"
                        for s in (
                            data[:, 0].mean(),
                            np.median(data[:, 0]),
                            data[:, 0].max(),
                            (data[:, 1] > 1.0e-6).sum(),
                            data[:, 2].sum(),
                            np.median(data[:, 3]),
                        )
                    ],
                    flush=True,
                )
    log("flow_sweep", rows=len(rows), seconds=time.monotonic() - start)


if __name__ == "__main__":
    with lock("aux"):
        sweep()
