"""Recompute the main estimate from snapshots; analyze temporal errors."""

import csv
import hashlib

import matplotlib.pyplot as plt
from base import cfg, load, np, root, run

from evaluate import row, write

d = load("ring")
y = d["y"]
test = set(map(tuple, d["p"].reshape(-1, 4)))
assert len(test) == 4096
for i in range(1536):
    with np.load(root / f"scale-v1/data/pair-{i:04}.npz") as t:
        assert not test.intersection(map(tuple, t["p"]))
values = {}
start = cfg.get("start_updates", 576)
snapshots = [start, 2 * start, 4 * start]
for k in snapshots:
    traces = []
    for seed in [11, 29, 67]:
        with np.load(run / f"models/forecast-{k}-{seed}.npz") as z:
            assert z["audit"] < 1.0e-6
            pred = z["pred"]
        traces.append(np.linalg.norm(pred - y, axis=2).mean(1) / np.sqrt(128))
        for j in range(4):
            s = slice(32 * j, 32 * (j + 1))
            row(
                "windows",
                updates=k,
                seed=seed,
                start_ms=j * 16,
                rmse=np.linalg.norm(pred[:, :, s] - y[:, :, s], axis=-1).mean()
                / np.sqrt(32),
            )
    values[k] = np.mean(traces, 0)
with (run / "paired.csv").open() as f:
    (r,) = [v for v in csv.DictReader(f) if int(v["primary"])]
delta = values[4 * start] - values[start]
np.testing.assert_allclose(delta.mean(), float(r["delta"]), atol=1e-10)
assert int((delta < 0).sum()) == int(r["wins"])
write()
fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
with (run / "seed.csv").open() as f:
    rows = list(csv.DictReader(f))
for ax, field, title in zip(
    axs, ["rmse", "f1"], ["Voltage RMSE (mV)", "Spike F1 within 1 ms"]
):
    matrix = np.array(
        [[float(r[field]) for r in rows if int(r["updates"]) == k] for k in snapshots]
    )
    ax.plot(snapshots, matrix, color="#9badaf", alpha=0.85)
    ax.plot(snapshots, matrix.mean(1), "o-", color="#006454", lw=2.3)
    ax.set(xticks=snapshots, xlabel="Total fine-tuning updates", title=title)
    ax.spines[["top", "right"]].set_visible(False)
fig.supxlabel(
    "Each gray line is a seed. Green shows the mean on 256 independent schedules.",
    fontsize=10,
)
fig.savefig(run / "updates.png", dpi=180)
files = (
    sorted((run / "data").glob("*.npz"))
    + sorted((run / "models").glob("*.pt"))
    + sorted((run / "models").glob("*.npz"))
)
(run / "cache.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(run))
        + "\n"
        for p in files
    )
)
print("paired difference", delta.mean())
