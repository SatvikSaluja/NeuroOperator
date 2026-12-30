"""Independent aggregation check from saved proposals and deterministic truth."""

import sys, numpy as np, pandas as pd
from pathlib import Path

P = Path("phase17")
n = int(sys.argv[1])
g = pd.read_csv(P / f"raw{n}.csv")
m = pd.read_csv(P / f"means{n}.csv")
M = np.load("phase15/cache/jac/30-0-default-0.025-0.001.npz")["J"][:, :2].reshape(
    30, -1
)
_, V = np.linalg.eigh(M @ M.T)
# Use the original SVD basis if the Gram eigengap is numerically unresolved.
W = np.linalg.svd(M, full_matrices=False)[0][:, 15:]
for i, rows in g.groupby("i"):
    a = np.stack([np.fromstring(s, sep=" ") for s in rows.estimate])
    e = a - np.random.default_rng(17071000 + i).uniform(-0.15, 0.15, 30)
    np.testing.assert_allclose(np.mean(abs(e), 1), rows.mae)
    np.testing.assert_allclose(np.sum((e @ W) ** 2, 1), rows.weak, atol=1e-6)
    np.testing.assert_allclose(np.sum(e**2, 1), rows.weak + rows.strong)
for key, r in g.groupby(["i", "noise", "method", "lam"]):
    assert len(r[r.selected == 1]) == 1 and np.isclose(
        r.loss.min(), r.loc[r.selected == 1, "loss"].iloc[0]
    )
for row in m.itertuples():
    method = row.method.removesuffix("_first")
    z = g[(g.method == method) & (g.lam == row.lam) & (g.noise == row.noise)]
    z = z[z.stage == 1] if method != row.method else z[z.selected == 1]
    assert len(z) == n
    np.testing.assert_allclose([z.mae.mean(), z.rmse.mean()], [row.mae, row.rmse])
print("verified", len(g), "proposals", len(m), "arms")
