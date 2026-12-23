"""Audit held-out cohorts and extend the screening diagnostic to intermediate gains."""

import csv
import hashlib

from scipy.optimize import minimize
from scipy.special import expit
from base import run
from stress_model import cfg, models, np, read

from evaluate import crossings, row, write

readings = {}
seen = set()
for split in ("train", "cal", "test", "mid", "general", "l5", "size"):
    d = read(split)
    if split in ["mid", "l5"]:
        prev = read("test" if split == "mid" else "general")
        for k in ["p", "x"]:
            np.testing.assert_array_equal(prev[k], d[k])
        if split == "l5":
            np.testing.assert_array_equal(prev["base_m"], d["base_m"])
    else:
        ids = set(map(tuple, d["p"].reshape(-1, 4)))
        assert not seen.intersection(ids)
        seen.update(ids)
    if split not in ["cal", "test", "mid"]:
        continue
    for k in [k for k in d if k + "_m" in d]:
        m = d[k + "_m"]
        np.testing.assert_allclose(m.sum(1), 0.0145 * float(k))
        a = []
        for s in cfg["seeds"]:
            with np.load(models / f"{split}-16-{k}-frozen-{s}.npz") as f:
                a.append(f["a"])
        v = np.stack(a)
        rate = crossings(v)[..., :32].mean((0, 2, 3)) * 2000
        spread = v.std(0) ** 2
        spread = np.sqrt(spread.mean((1, 2)))
        err = np.linalg.norm(v - d[k], axis=-1).mean((0, 2)) / np.sqrt(128)
        readings[split, k] = np.stack(
            [np.full(len(err), float(k)), rate, spread, err], axis=1
        )
for n in [32, 64, 128]:
    d = read("size", n)
    base = read("size")
    for k in ["x", "p"]:
        np.testing.assert_array_equal(d[k][:, :16], base[k])


def stack(group):
    return np.concatenate([v for (s, k), v in readings.items() if s == group])


cal = stack("cal")


def transform(v):
    return np.c_[np.ones(len(v)), (v[:, :3] - cal[:, :3].mean(0)) / cal[:, :3].std(0)]


x = transform(cal)
target = cal[:, 3] > 10
fit = minimize(
    lambda b: (np.logaddexp(0, x @ b) - target * (x @ b)).sum() + 0.5 * b[1:] @ b[1:],
    np.zeros(4),
    method="BFGS",
)
assert fit.success or np.linalg.norm(fit.jac) < 1e-4
probs = lambda v: expit(transform(v) @ fit.x)
# Highest score cutoff retaining at least 90% of observed failures in calibration.
cut = np.sort(probs(cal)[target])[::-1][int(np.ceil(0.9 * target.sum())) - 1]
for group in ("cal", "test", "mid"):
    v = stack(group)
    if group == "test":
        with (run / "risk.csv").open() as f:
            old = list(csv.DictReader(f))
        np.testing.assert_allclose(probs(v), [float(r["risk"]) for r in old], atol=1e-5)
        np.testing.assert_allclose(v[:, 3], [float(r["error"]) for r in old])
    for gain in [0, *np.unique(v[:, 0])]:
        q = v[v[:, 0] == gain] if gain else v
        for t in [0.5, cut]:
            bad = q[:, 3] > 10
            flag = probs(q) >= t
            row(
                "sensitive",
                cohort=group,
                gain=gain or "all",
                threshold=t,
                n=len(q),
                failures=bad.sum(),
                caught=(flag & bad).sum(),
                false_alarms=(flag & ~bad).sum(),
                retained=(~flag).sum(),
                retained_rmse=q[~flag, 3].mean() if not flag.all() else "",
            )
with (run / "paired.csv").open() as f:
    primary = next(csv.DictReader(f))
np.testing.assert_allclose(
    float(primary["delta"]),
    (readings["test", "4.0"][:, 3] - readings["test", "1.0"][:, 3]).mean(),
)
write()
files = sorted((run / "data").glob("*.npz")) + sorted(models.glob("*.*"))
files += sorted((run / "data").glob("clock*.npy"))
(run / "cache.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(run))
        + "\n"
        for p in files
    )
)
print("verified primary comparison, splits, screening and", len(files), "cache entries")
