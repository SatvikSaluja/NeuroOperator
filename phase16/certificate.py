"""Compare global, projected linear, projected asinh and direct calibrated bounds."""

from design import (
    C,
    P,
    setup,
    predict,
    info,
    noise,
    basis,
    dims,
    guard,
    save,
    write,
    ci,
)
import numpy as np
import sys


def transform(e, k):
    return 2 * k * np.arcsinh(e / (2 * np.sqrt(k)))


def record(n, i, W, Y, J):
    guard()
    path = C / f"cert-{n}-{i}.npz"
    if path.exists():
        return
    with np.load(C / f"{n}-{i}.npz") as z:
        base, V = basis(z["F"])
        truth = z["J"][1:129].astype(float)
    est = predict(i, W, Y, J)[1].mean(0)
    H = V.T @ base @ V
    k = V.shape[1]
    projection = V @ np.linalg.inv(np.linalg.cholesky(H).T) / noise(n)
    X = truth @ projection
    Xhat = est @ projection

    def score(x):
        return np.linalg.slogdet(np.eye(k) + x.swapaxes(-1, -2) @ x)[1]

    numerical, approx = score(X), score(Xhat)
    direct = abs(approx - numerical)
    global_err = np.linalg.norm(est - truth, axis=(1, 2)) / (
        noise(n) * np.sqrt(np.linalg.eigvalsh(H)[0])
    )
    projected = np.linalg.norm(X - Xhat, axis=(1, 2))
    assert np.all(np.isfinite(direct)) and np.all(projected <= global_err + 1e-5)
    assert np.all(direct <= transform(projected, k) + 1e-5)
    assert np.all(transform(projected, k) <= np.sqrt(k) * projected + 1e-5)
    save(
        path,
        truth=numerical,
        approx=approx,
        errors=[global_err.max(), projected.max(), direct.max()],
    )


def analyze(n):
    import pandas as pd

    def read(i):
        with np.load(C / f"cert-{n}-{i}.npz") as z:
            return dict(z)

    k = dims[n] // 2
    calibration = np.stack([read(i)["errors"] for i in range(64, 192)])
    a, b, c = np.sort(calibration, axis=0)[116]
    widths = dict(
        global_linear=np.sqrt(k) * a,
        projected_linear=np.sqrt(k) * b,
        projected_asinh=transform(b, k),
        direct=c,
    )
    rows = []
    for i in range(192, 384):
        z = read(i)
        order = np.argsort(-z["approx"])
        v = z["truth"][order]
        m = z["approx"][order]
        for label, radius in widths.items():
            covered = int(np.max(abs(v - m)) <= radius)
            best = -np.inf
            for j in range(1, 9):
                best = max(best, v[j - 1])
                cert = max(0.0, m[j] + radius - best)
                loss = v.max() - best
                violation = int(loss > cert + 1e-9)
                assert not (covered and violation)
                for budget in (1, 2, 4, 8):
                    if j == budget or (cert == 0 and j < budget):
                        calls = 2 * dims[n] * j
                        rows.append(
                            dict(
                                system=n,
                                i=i,
                                split="id" if i < 320 else "shift",
                                method=label,
                                budget=budget,
                                covered=covered,
                                width=2 * radius,
                                certificate=cert,
                                regret=loss,
                                violation=violation,
                                calls=calls,
                                early=int(j < budget),
                                regret_per_call=loss / calls,
                            )
                        )
                if cert == 0:
                    break
    g = pd.DataFrame(rows)
    assert len(g) == 192 * 16 and not g.duplicated(["i", "method", "budget"]).any()
    write(P / f"cert_profiles-{n}.csv", rows)
    s = g.drop(columns=["i", "system"]).groupby(["split", "method", "budget"]).mean()
    s.to_csv(P / f"cert_means-{n}.csv")
    comparisons = []
    for (split, budget), frame in g.groupby(["split", "budget"]):
        for metric in ("certificate", "regret", "calls", "covered"):
            table = frame.pivot(index="i", columns="method", values=metric)
            for q in table:
                if q == "global_linear":
                    continue
                delta, lo, hi = ci((table[q] - table.global_linear).to_numpy())
                comparisons.append(
                    dict(
                        system=n,
                        split=split,
                        budget=budget,
                        metric=metric,
                        method=q,
                        reference="global_linear",
                        n=len(table),
                        delta=delta,
                        lo=lo,
                        hi=hi,
                    )
                )
    assert len(comparisons) == 96
    write(P / f"cert_diff-{n}.csv", comparisons)


if __name__ == "__main__":
    domain = sys.argv[1]
    W, Y, J = setup(domain)
    for i in range(64, 384):
        record(domain, i, W, Y, J)
    analyze(domain)
    print(domain, "320 profiles checked", flush=True)
