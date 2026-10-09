"""Registered equivalence checks for exact spatial compression, discovery cohort."""

import csv, time
from common import LOG, lock
from hybrid import guard
from compare_cable import case


def main():
    dest = LOG / "packed.csv"
    stop = time.monotonic() + 840
    saved = set()
    if dest.exists():
        with dest.open() as f:
            saved = {(int(r["i"]), int(r["n"])) for r in csv.DictReader(f)}
    for i in range(128):
        guard(stop)
        for n in (40, 20):
            if (i, n) in saved:
                continue
            data = case("val", i, n, kind="packed")
            with dest.open("a") as f:
                w = csv.DictWriter(f, fieldnames=data)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(data)
    with dest.open() as f:
        rows = list(csv.DictReader(f))
    print(
        len(rows),
        {
            k: max(float(r[k]) for r in rows)
            for k in ["rel", "unmatched", "shift", "native", "volt"]
        },
    )


if __name__ == "__main__":
    with lock("solver2"):
        main()
