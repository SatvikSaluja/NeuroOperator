"""Recompute primary contrast and check graph inputs, checkpoint hashes and interval sensitivity."""

import csv
import hashlib

from base import cfg, load, np, root, run
from scipy.sparse.csgraph import connected_components

from evaluate import crossings, row, write

d = load("pair")
n = len(d["x"])


def read(tag, s):
    with np.load(run / f"models/9216-{s}-{tag}.npz") as z:
        return z["pred"]


for name in ["ring", "rewired", "sparse", "full", "wrong"]:
    m = d[name + "_edges"]
    assert not np.diagonal(m, axis1=1, axis2=2).any()
    count = (m > 0).sum(1)
    assert np.all(count == (1 if name in ["ring", "rewired"] else 4))
    row(
        "graphs",
        graph=name,
        strongly_connected=sum(
            connected_components(a, directed=True, connection="strong")[0] == 1
            for a in m
        ),
        edge_count=int(count[0].sum()),
        distinct=len(np.unique(m, axis=0)),
        total_strength=m.sum((1, 2)).mean(),
    )
assert all(
    np.allclose(d[k + "_edges"].sum((1, 2)), d["ring_edges"].sum((1, 2)))
    for k in ["sparse", "wrong", "rewired"]
)
for k in ["sparse", "wrong"]:
    m = d[k + "_edges"]
    assert np.allclose(m.sum(1), 0.0145)
    assert np.allclose(m[:, ::2, :].sum(1), 0.0035)
    assert np.allclose(m[:, 1::2, :].sum(1), 0.011)
assert not np.any(np.all(d["sparse_edges"] == d["wrong_edges"], axis=(1, 2)))
gaps = []
for s in cfg["seeds"]:
    truth = d["sparse"]

    def err(label):
        return np.linalg.norm(read(label, s) - truth, axis=-1).mean(1) / np.sqrt(
            truth.shape[-1]
        )

    gap = err("sparse") - err("wrong")
    gaps.append(gap)
    row("primary_seed", seed=s, delta=gap.mean(), wins=int((gap < 0).sum()))
    for name in ["ring", "rewired", "sparse", "full"]:
        y = d[name]
        v = read(name, s)
        for j in range(2):
            t = y[:, j::2]
            a = v[:, j::2]
            row(
                "population",
                graph=name,
                seed=s,
                cell="EI"[j],
                relative=np.linalg.norm(a - t) / np.linalg.norm(t),
                centered=np.linalg.norm(a - t)
                / np.linalg.norm(t - t.mean(2, keepdims=True)),
                ref_spikes=crossings(t).sum(),
                pred_spikes=crossings(a).sum(),
            )
with (run / "paired.csv").open() as f:
    (r,) = [r for r in csv.DictReader(f) if int(r["primary"])]
np.testing.assert_allclose(np.mean(gaps), float(r["delta"]), atol=1e-10)
assert int((np.mean(gaps, axis=0) < 0).sum()) == int(r["wins"])
write()
files = sorted((run / "data").glob("*.npz")) + sorted((run / "models").glob("*.npz"))
for k in cfg["snapshots"]:
    for s in cfg["seeds"]:
        for j in range(2):
            files.append(
                root
                / ("long-v1" if k == 2304 else "long-v2")
                / f"models/{j}-{s}-{k}.pt"
            )
assert len(files) == n + 36 + 12
(run / "cache.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        + "  "
        + str(p.relative_to(root))
        + "\n"
        for p in files
    )
)
print("verified", len(files), np.mean(gaps))
