"""Rebuild sensitivity fractions from archived residuals and fresh finite differences."""

from metrics import *


def replay():
    data = []
    legacy = Path("docs/review-2026-12-30/local.csv")
    if legacy.exists():
        with legacy.open() as f:
            reference = list(csv.DictReader(f))
        for h in (0.001, 0.0001):
            J = np.load(C / f"jac/20-0-default-0.025-{h}.npz")["J"]
            for scope, stop in [("fit", 2), ("all", 5)]:
                ref = np.array(
                    [
                        float(r["sensitivity_" + scope + "_mV_per_multiplier"])
                        for r in reference
                        if float(r["step_multiplier"]) == h
                    ]
                )
                z = np.sqrt(np.mean(J[:, :stop] ** 2, axis=(1, 2)))
                diff = abs(z - ref).max()
                data.append(
                    dict(check=f"default_RMS_{scope}_{h}", n=len(ref), max_diff=diff)
                )
    for d in [10, 20, 30]:
        for arm in ["truth", "cma", "abc", "hybrid"]:
            errs = []
            for i in range(32):
                f = C / f"jac/{d}-{i}-{arm}-0.025-0.001.npz"
                if not f.exists():
                    continue
                with (
                    np.load(f) as z,
                    np.load(
                        f"phase14/cache/fit/jobs/1-{d}-{i}-{'hybrid' if arm == 'truth' else arm}.npz"
                    ) as b,
                ):
                    errs.append(
                        abs(z["y"][:2] - b["y" if arm == "truth" else "3600"]).max()
                    )
            if errs:
                data.append(
                    dict(check=f"{arm}_voltage_{d}", n=len(errs), max_diff=max(errs))
                )
    write(P / "replay.csv", data)
    assert max(z["max_diff"] for z in data) < 1e-5


def summarize():
    files = sorted((P / "weak").glob("*-*-*-*-*.csv"))
    selected = []
    N = 0
    for path in files:
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            N += 1
            if int(row["k"]) == int(row["d"]) / 2:
                selected.append(row)
            assert 0 <= float(row["fraction"]) <= 1.00000001
            if row["k"] == row["d"]:
                assert abs(float(row["fraction"]) - 1) < 1e-8
    print(len(files), N, len(selected))
    write(P / "half.csv", selected)
    if len(files) == 84:
        assert N == 24960


def independent():
    # Cell-specific SVD of transposed Jacobians. No import of the production analyzer.
    for d in [10, 20, 30]:
        vals = []
        for i in range(32):
            with np.load(f"phase14/cache/fit/jobs/1-{d}-{i}-hybrid.npz") as b:
                e = b["3600_estimate"] - b["truth"]
            J = np.load(C / f"jac/{d}-{i}-truth-0.025-0.001.npz")["J"]
            L = np.linalg.svd(J[:, :2].reshape(d, -1), full_matrices=False)[0]
            vals.append([np.linalg.norm(L[:, d // 2 :].T @ e) ** 2, e @ e])
        a, b = np.sum(vals, 0)
        with (P / f"weak/{d}-truth-0.025-0.001-0.csv").open() as f:
            r = next(
                row
                for row in csv.DictReader(f)
                if (row["method"], row["scale"], row["protocol"], int(row["k"]))
                == ("hybrid", "gain", "fit", d // 2)
            )
        print(d, a / b)
        np.testing.assert_allclose(a / b, float(r["fraction"]), rtol=1e-7)


if __name__ == "__main__":
    replay()
    independent()
    summarize()
