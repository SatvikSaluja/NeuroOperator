"""Verify disjoint configurations, isolated donor events and primary estimates."""

import csv
import hashlib

from base import cfg, np, path, run

seen = set()
paths = []
for group, n in [("pair", 384), ("test", 96), ("mixedring", 96)]:
    for i in range(n):
        f = path(group, i)
        with np.load(f) as d:
            for p in d["p"]:
                assert tuple(p) not in seen
                seen.add(tuple(p))
            if group != "pair":
                continue
            with (
                np.load(path("pair", (i + 1) % n)) as src,
                np.load(path("donor", i)) as donor,
            ):
                expected = d["x"].copy()
                spikes = np.diff((src["solo"] >= 0).astype(int), axis=1, prepend=0) == 1
                for c, g in enumerate(cfg["coupling"]):
                    expected[1 - c, c + 1, 4:] += g * spikes[c, :-4]
                np.testing.assert_array_equal(expected, donor["x"])
                np.testing.assert_array_equal(d["p"], donor["p"])
for out, arm in [(run, "matched"), (run / "donor", "donor")]:

    def read(k):
        with (out / (k + ".csv")).open() as f:
            return list(csv.DictReader(f))

    def scores(a):
        return np.array(
            [
                float(r["rmse"])
                for r in read("cases")
                if (r["arm"], r["mode"], r["protocol"]) == (a, "online", "standard")
            ]
        )

    y = scores(arm) - scores("solo")
    (primary,) = [r for r in read("paired") if int(r["primary"])]
    assert len(y) == 96
    np.testing.assert_allclose(y.mean(), float(primary["delta"]))
    print(arm, y.mean(), max(float(r["max_mV"]) for r in read("replay")))
paths = sorted((run / "data").glob("*.npz")) + sorted((run / "models").glob("*.pt"))
assert len(paths) == 1368
(run / "cache.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(run))
        + "\n"
        for p in paths
    )
)
