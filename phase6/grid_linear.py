"""Secondary noncausal ridge FIR corrections trained across two integration grids."""

import sys

from grid_eval import write
from grid_fit import collect, np, relative, root, time


def matrix(d, arm):
    raw = d["q"] if arm == "q" else d["f"]
    g = (40 / d["n"])[:, None, None]
    w = np.lib.stride_tricks.sliding_window_view(
        np.pad(raw, ((0, 0), (0, 0), (3, 3))), 7, axis=2
    )
    x = w.transpose(0, 2, 1, 3).reshape(len(raw), 80, -1)
    x = np.concatenate([g * g * x, g * g * g * x], -1)
    if arm == "both":
        diff = (d["q"] - d["f"]).transpose(0, 2, 1)
        x = np.concatenate([x, diff, diff * g], -1)
    return raw, x


def fit():
    tr = collect(range(96), [40, 160])
    va = collect(range(96, 120), [40, 160])
    rows = []
    out = {}
    for arm in ["q", "f", "both"]:
        raw, x = matrix(tr, arm)
        denom = np.linalg.norm(tr["y"].sum(1), axis=1)[:, None, None]
        a = (x / denom).reshape(-1, x.shape[-1])
        b = ((tr["y"] - raw).transpose(0, 2, 1) / denom).reshape(-1, 2)
        raw, x = matrix(va, arm)
        best = np.inf
        for lam in [1e-8, 1e-6, 1e-4, 0.01, 1]:
            co = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b)
            r = (
                relative(raw + (x @ co).transpose(0, 2, 1), va["y"])
                .reshape(-1, 2)
                .mean(0)
            )
            rows.append(dict(arm=arm, ridge=lam, validation40=r[0], validation160=r[1]))
            if r.mean() < best:
                best = r.mean()
                out[arm] = co
    write("linear_validation", rows)
    np.savez(root / "models" / "linear.npz", **out)


def evaluate():
    rows = []
    boot = np.random.default_rng(12973).integers(64, size=(10000, 64))
    for n in [40, 80, 160, 320]:
        d = collect(range(120, 184), [n])
        with np.load(root / "models" / "linear.npz") as z:
            for arm in z.files:
                co = z[arm]
                start = time.perf_counter()
                for _ in range(20):
                    raw, x = matrix(d, arm)
                    y = raw + (x @ co).transpose(0, 2, 1)
                cost = (time.perf_counter() - start) / 20 / 64
                if arm != "f":
                    cost += d["qcost"].mean()
                if arm != "q":
                    cost += d["fcost"].mean()
                e = relative(y, d["y"])
                delta = e - relative(d["f"], d["y"])
                lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        grid=n,
                        base=arm,
                        error=e.mean(),
                        seconds=cost,
                        delta_vs_f=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    write("linear", rows)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        evaluate()
