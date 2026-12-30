from library import *
from metrics import write
import pandas as pd


def check(n):
    a = np.stack([params(n, i)[0] for i in range(384)])
    assert len(np.unique(a, axis=0)) == 384
    x = drives(n)
    rec = pd.read_csv(P / f"ceiling-{n}.csv")
    for k in [32, 64, 128]:
        for size in [1, 2]:
            z = rec[(rec.k == k) & (rec["size"] == size)]
            assert len(z) == 3 and z.fixed.nunique() == 1
            assert np.allclose(z.delta, z.oracle - z.fixed_score)
    for i in [0, 63, 64, 191, 192, 319, 320, 383]:
        z = np.load(C / f"{n}-{i}.npz")
        assert np.isfinite(z["J"]).all()
        F = z["F"]
        B, V = basis(F)
        H = V.T @ B @ V
        W = z["J"][1:129] @ V @ np.linalg.inv(np.linalg.cholesky(H).T) / noise(n)
        u = np.log1p(np.linalg.svd(W, compute_uv=False) ** 2).sum(1)
        np.testing.assert_allclose(u, gain(B, V, F[1:129]), rtol=1e-5, atol=1e-6)
    print(n, "independent gain and split checks passed")


def horizon():
    files = list(P.glob("horizon-*-*.csv"))
    assert len(files) == 18
    h = pd.concat([pd.read_csv(f) for f in files])
    assert len(h) == 576
    assert not h.duplicated(["mode", "seed", "i", "dt", "H"]).any()
    h.groupby(["mode", "dt", "H"])[
        ["rmse", "rel", "f1_1", "f1_0.5", "jac"]
    ].mean().to_csv(P / "horizon.csv")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        check(n)
    if len(list(P.glob("horizon-*-*.csv"))) == 18:
        horizon()
