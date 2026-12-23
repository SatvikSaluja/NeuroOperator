"""Independent paired confirmation. Never select a model from these outcomes."""

from base import cfg, root, run, np
from stress_model import read, models
from evaluate import scores, rmse, write, row
import hashlib

tr = read("train")
d = read("test")


def identities(x):
    return set(map(tuple, x.reshape(-1, 4)))


ids = identities(tr["p"]) | identities(d["p"])
assert len(ids) == 320 * 16
for prefix in ["train16", "test16", "cal16"]:
    for f in (root / "stress-v1/data").glob(prefix + "-*.npz"):
        with np.load(f) as a:
            assert not ids.intersection(identities(a["p"]))
n = len(d["p"])
boot = np.random.default_rng(66218).integers(n, size=(10000, n))
for gain in cfg["gain"]:
    k = str(float(gain))
    y = d[k]
    errs = {}
    for arm in ["frozen", "weak", "mixed"]:
        errors = []
        spikes = []
        preds = []
        for s in cfg["seeds"]:
            with np.load(models / f"test-16-{k}-{arm}-{s}.npz") as f:
                v = f["a"]
            preds.append(v)
            errors.append(rmse(v, y).mean(1))
            met = scores(v.reshape(-1, 128), y.reshape(-1, 128))
            spikes.append(met["f1"])
            row("seed", gain=gain, arm=arm, seed=s, **met)
        errs[arm] = np.mean(errors, 0)
        ensemble = np.mean(preds, 0)
        e = rmse(ensemble, y).mean(1)
        f1 = scores(ensemble.reshape(-1, 128), y.reshape(-1, 128))["f1"]
        lo, hi = np.quantile(errs[arm][boot].mean(1), [0.025, 0.975])
        row(
            "summary",
            gain=gain,
            arm=arm,
            mean=errs[arm].mean(),
            low=lo,
            high=hi,
            f1=np.mean(spikes),
            fail=int(errs[arm].mean() > 10 or np.mean(spikes) < 0.90),
            ensemble=e.mean(),
            ensemble_f1=f1,
        )
    for a, b in [("mixed", "weak"), ("mixed", "frozen"), ("weak", "frozen")]:
        gap = errs[a] - errs[b]
        lo, hi = np.quantile(gap[boot].mean(1), [0.025, 0.975])
        row(
            "paired",
            gain=gain,
            arm=a,
            control=b,
            delta=gap.mean(),
            low=lo,
            high=hi,
            wins=int((gap < 0).sum()),
            primary=int((gain, a, b) == (4, "mixed", "weak")),
        )
    for i in range(n):
        row("cases", gain=gain, case=i, **{a: v[i] for a, v in errs.items()})
write()
files = (
    sorted((run / "data").glob("*.npz"))
    + sorted(models.glob("*.pt"))
    + sorted(models.glob("*.npz"))
)
assert len(files) == 320 + 6 + 36
(run / "cache.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(run))
        + "\n"
        for p in files
    )
)
