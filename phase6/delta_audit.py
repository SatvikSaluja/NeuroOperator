"""Independently reconstruct paired intervention norms on both reference grids."""

import csv
import hashlib

from base import cfg, load, np, run

from evaluate import row, write

n = cfg["splits"]["test"]
cfg["splits"]["fine"] = n
ref = load("test")["y"]
fine = load("fine")["y"]
truth = (fine[:, 1] - fine[:, 0]).reshape(n, -1)
base = (ref[:, 1] - ref[:, 0]).reshape(n, -1)
print("grid discrepancy", np.linalg.norm(base - truth) / np.linalg.norm(truth))
boot = np.random.default_rng(382691).integers(n, size=(10000, n))
with (run / "summary.csv").open() as f:
    expected = {r["arm"]: float(r["relative"]) for r in csv.DictReader(f)}
for grid, obs in [(40, base), (160, truth)]:
    est = {}
    mag = (obs * obs).sum(1)
    for arm in ["frozen", "plain", "difference"]:
        errs = []
        for s in cfg["seeds"]:
            with np.load(run / f"models/out-{arm}-{s}.npz") as z:
                v = z["pred"]
                assert np.isfinite(z["online"]).all()
            sim = (v[:, 1] - v[:, 0]).reshape(n, -1)
            errs.append(((obs - sim) ** 2).sum(1))
        e = np.array(errs)
        value = np.sqrt(e.sum(1) / mag.sum()).mean()
        if grid == 40:
            np.testing.assert_allclose(value, expected[arm], atol=1e-10)
        est[arm] = (value, np.sqrt(e[:, boot].sum(-1) / mag[boot].sum(-1)).mean(0))
    for arm in ["difference", "frozen"]:
        v = est[arm][0]
        lo, hi = np.quantile(est[arm][1] - est["plain"][1], [0.025, 0.975])
        row(
            "grids",
            grid=grid,
            arm=arm,
            relative=v,
            plain=est["plain"][0],
            delta=v - est["plain"][0],
            low=lo,
            high=hi,
        )
write()
files = (
    sorted((run / "data").glob("*.npz"))
    + sorted((run / "models").glob("*.pt"))
    + sorted((run / "models").glob("*.npz"))
)
assert len(files) == 384 + 192 + 96 + 192 + 12 + 9
(run / "cache.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(run))
        + "\n"
        for p in files
    )
)
