"""Serial timing and independent replay. No training, separated from queue timings."""

import csv
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import grid
import numpy as np

mode = sys.argv[1]
rows = []
original = grid.data
for n in [40, 320]:
    for i in [0, *range(120, 128)]:
        with tempfile.TemporaryDirectory() as folder:
            grid.data = Path(folder)
            t = perf_counter()
            grid.make(i, n, mode)
            wall = perf_counter() - t
            path = grid.file(i, n, mode)
            with np.load(path) as a, np.load(original / path.name) as b:
                for k in (
                    ["y", "spikes"]
                    if mode == "ref"
                    else ["q", "f", "q_count", "f_count"]
                ):
                    np.testing.assert_array_equal(a[k], b[k])
                if i:
                    rows.append(
                        [i, n, float(a["seconds"] if mode == "ref" else a["f_s"]), wall]
                    )
with (grid.root / ("serial-" + mode + ".csv")).open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["case", "grid", "seconds", "total_with_save"])
    w.writerows(rows)
