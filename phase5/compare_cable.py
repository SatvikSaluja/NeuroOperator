"""Independent validation against full recorded simulator trajectories, development only."""

import csv
import sys
import time

import numpy as np
from common import LOG, ROOT, lock, log, path, resources
from engine import run


def case(
    split,
    i,
    n,
    lib="cable",
    kind="full",
    variant="base",
    method="exact",
    density=0,
    ref=None,
):
    with np.load(path(split, i, ref or n, variant)) as d:
        p = d["p"]
        tic = time.perf_counter()
        q = run(
            p,
            n,
            kind,
            e=d["events"] if variant == "swap" else None,
            variant=variant,
            lib=lib,
            method=method,
            density=density,
        )
        elapsed = time.perf_counter() - tic
        y = d["y"]
        err = lambda x, y: np.linalg.norm(x - y) / np.linalg.norm(y)
        ds = []
        diff = 0
        g = d["gids"]
        ts = d["times"]
        for j in range(24):
            a = ts[g == j]
            b = q["spikes"][j, : q["counts"][j]] / n
            ds.extend(abs(a[: len(b)] - b[: len(a)]))
            diff += abs(len(a) - len(b))
        row = {
            "split": split,
            "i": i,
            "n": n,
            "variant": variant,
            "lib": lib,
            "mesh": kind,
            "seconds": elapsed,
            "refsec": float(d["seconds"]),
            "rel": err(q["y"].sum(0), y.sum(0)),
            "upper": err(q["y"][0], y[0]),
            "deep": err(q["y"][1], y[1]),
            "unmatched": diff,
            "shift": max(ds, default=0),
        }
        if ref is None:
            stride = n // (5 if n % 5 == 0 else 4)
            row.update(
                volt=np.max(abs(d["volt"] - q["volt"][:, ::stride])),
                native=err(q["native"], d["native"]),
                cell=err(q["cell"][:, :, ::stride], d["cell"]),
            )
        return row


def main(lib):
    t = time.monotonic()
    rows = []
    out = LOG / f"check-{lib}.csv"
    for n in [40, 20, 25, 30, 32, 16]:
        for i in range(128):
            if not path("val", i, n).exists():
                break
            if i % 16 == 0 and (
                not resources()["workers"]
                or (ROOT / "STOP").exists()
                or time.monotonic() - t > 500
            ):
                return
            row = case("val", i, n, lib)
            with out.open("a" if rows else "w") as f:
                w = csv.DictWriter(f, fieldnames=row)
                if not rows:
                    w.writeheader()
                w.writerow(row)
            rows.append(row)
        s = [r for r in rows if r["n"] == n]
        if s:
            print(
                lib,
                n,
                len(s),
                np.round(np.median([v["seconds"] for v in s]), 4),
                *[
                    f"{key} {max(r[key] for r in s):.3g}"
                    for key in ("rel", "unmatched", "shift", "volt", "native")
                ],
                flush=True,
            )
    log("cable_checked", lib=lib, count=len(rows), elapsed=time.monotonic() - t)


if __name__ == "__main__":
    with lock("aux"):
        main(sys.argv[1])
