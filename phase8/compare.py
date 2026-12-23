"""Verify archived results independently of machine-specific latency columns."""

from pathlib import Path
import csv, sys
import numpy as np

root = Path(sys.argv[1])
checked = 0
ignore = set(
    "ms setup at10k at100k break10 break20 break40 break80 seconds model_s solver_s total_s speed model_ms solver_ms mean_saved_s lo_s hi_s break_even".split()
)
for path in sorted(root.glob("*.csv")):
    # These tables have a separate frozen-input rerun and comparator.
    if path.stem in ("depth_pairs", "depth_scores", "replica_pairs", "replica_scores"):
        continue
    if path.stem in ("clone", "audit", "provenance"):
        continue
    expected = list(csv.DictReader(path.open()))
    got = list(csv.DictReader((Path("phase8") / path.name).open()))
    assert len(expected) == len(got), path
    for i, (a, b) in enumerate(zip(expected, got)):
        assert a.keys() == b.keys()
        for k, v in a.items():
            if (
                k in ignore
                and path.stem in ("sync", "drift", "reclock", "cost")
                and not (k == "ms" and path.stem == "drift")
            ):
                continue
            checked += 1
            if v != b[k]:
                np.testing.assert_allclose(
                    float(b[k]),
                    float(v),
                    atol=1e-5,
                    rtol=1e-5,
                    err_msg=f"{path}:{i}:{k}",
                )
print(checked, "non-timing fields matched")
