"""Feedback design and bounded re-estimation with direct HNN replay."""

import json
import os
import sys
from functools import lru_cache
import numpy as np
from design import (
    C,
    P,
    info,
    basis,
    gain,
    order,
    fixed,
    params,
    drives,
    guard,
    metrics,
    write,
    ci,
)
from scipy.optimize import lsq_linear

K = 32
D = 10
arms = ["feedback", "frozen", "fixed", "random", "projected", "D", "A", "E", "schur"]
cols = ["mae", "parameter_rmse", "weak", "gap", "rmse", "rel", "f1_1", "f1_0.5"]


def fit(a, y, J, observed, solve):
    """Only arrays for the chosen prefix are passed in."""
    v = y.ravel()
    t = observed.ravel()
    M = J.reshape(-1, D).copy()
    u = np.zeros(D)
    losses = []
    proposals = []
    for _ in range(4):
        guard()
        H = M.T @ M + 1600 * np.eye(D)
        L = np.linalg.cholesky(H)
        rhs = M.T @ (t - v + M @ u)
        result = lsq_linear(
            L.T, np.linalg.solve(L, rhs), bounds=(-a, 1 - a), method="bvls"
        )
        if not result.success:
            raise ArithmeticError(str(result.message))
        w = result.x
        p = a + w
        assert np.all(p >= -1e-10) and np.all(p <= 1 + 1e-10)
        new = solve(p).ravel()
        loss = float((new - t) @ (new - t) + 1600 * w @ w)
        if not np.isfinite(loss):
            raise ArithmeticError("nonfinite HNN fit")
        losses.append(loss)
        proposals.append(p)
        s = w - u
        if s @ s > 1e-20:
            M += np.outer(new - v - M @ s, s) / (s @ s)
        u, v = w, new
    best = int(np.argmin(losses))
    return proposals[0], proposals[best], best, losses


def choose(p, ids, centers, library):
    w = (0.01 + ((centers - p) ** 2).sum(1)) ** -2
    G = np.einsum("b,bijk->ijk", w / w.sum(), library)
    H = 1600 * np.eye(D) + G[ids].sum(0)
    score = np.trace(np.linalg.inv(H + G), axis1=-1, axis2=-2)
    score[ids] = np.inf
    return int(np.argmin(score))


def run(i, c, centers, library, dev_fixed):
    guard()
    file = C / f"closed-{i}.csv"
    if file.exists():
        return
    a, b = params("hnn", i)
    z = dict(np.load(C / f"hnn-{i}.npz"))
    noise = np.random.default_rng(16100000 + i).normal(size=z["truth"].shape)
    x = drives("hnn")
    F = z["F"][: K + 1]
    B, V = basis(F)
    numerical = {name: order(B, V, F[1:], name, K)[:4] for name in arms[4:]}
    seq = dict(
        numerical,
        fixed=dev_fixed[:4],
        random=np.random.default_rng(16400000 + i).permutation(K)[:4] + 1,
    )
    limit = gain(B, V, F[numerical["projected"]].sum(0))
    actual = 0

    @lru_cache(None)
    def refit(prefix):
        nonlocal actual
        ids = list(prefix)
        actual += 4 * len(ids)
        return fit(
            a,
            z["y"][ids],
            z["J"][ids],
            z["truth"][ids] + noise[ids],
            lambda p: c.solve(p, x[ids]),
        )

    paths = {}
    for arm in arms:
        ids = [0]
        history = []
        for stage in range(5):
            first, best, pick, losses = refit(tuple(ids))
            history.append((pick, losses))
            if stage == 4:
                break
            if arm in seq:
                j = int(seq[arm][stage])
            else:
                j = choose(best if arm == "feedback" else a, ids, centers, library)
            assert j not in ids and 1 <= j <= K
            ids.append(j)
        paths[arm] = ids, first, best, history
    # No target evaluation is performed before the last decision.
    np.testing.assert_allclose(c.solve(b, x[-1:])[0], z["truth"][-1], atol=1e-5, rtol=0)
    rows = []
    for arm, (ids, first, best, history) in paths.items():
        gap = limit - gain(B, V, F[ids[1:]].sum(0))
        for method, p in [("first", first), ("best", best)]:
            guard()
            voltage = c.solve(p, x[-1:])
            error = p - b
            rows.append(
                dict(
                    i=i,
                    arm=arm,
                    method=method,
                    ids=" ".join(map(str, ids)),
                    history=json.dumps(history),
                    estimate=json.dumps(p.tolist()),
                    mae=abs(error).mean(),
                    parameter_rmse=np.sqrt(error @ error / D),
                    weak=np.linalg.norm(error @ V),
                    gap=gap,
                    shared_center_traces=105,
                    additional_design_traces=560 if arm in numerical else 0,
                    nonlinear_traces=60,
                    score_traces=1,
                    **metrics(z["truth"][-1:], voltage, 0.5, True),
                )
            )
    # Actual distinct simulations across the shared run, charged only once per profile.
    rows[0].update(actual_fit_traces=actual, actual_score_traces=len(rows) + 1)
    write(file, rows)
    print(i, actual, flush=True)


def worker(slot):
    sys.path.insert(0, "phase14/fitting")
    from physical import Cell

    c = Cell()
    c.sim.steps = 20
    centers = np.stack([params("hnn", j)[0] for j in range(64)])
    library = np.stack([np.load(C / f"hnn-{j}.npz")["F"][: K + 1] for j in range(64)])
    dev_fixed = fixed("hnn", K)[1]
    for i in range(192 + slot, 320, 2):
        run(i, c, centers, library, dev_fixed)


def report():
    import pandas as pd

    df = pd.concat([pd.read_csv(C / f"closed-{i}.csv") for i in range(192, 320)])
    assert len(df) == 128 * 18 and not df.duplicated(["i", "arm", "method"]).any()
    assert df.groupby(["i", "arm"]).ids.nunique().eq(1).all()
    assert df.actual_fit_traces.count() == 128
    assert all(len(set(q.split())) == 5 and q.startswith("0 ") for q in df.ids)
    out = []
    for label, frame, key, ref in [
        ("selection", df[df.method == "best"], "arm", "feedback")
    ] + [(arm, df[df.arm == arm], "method", "best") for arm in arms]:
        for col in cols:
            a = frame.pivot(index="i", columns=key, values=col)
            for other in a:
                if other == ref:
                    continue
                diff = (a[ref] - a[other]).dropna()
                m, l, h = ci(diff.to_numpy())
                out.append(
                    dict(
                        context=label,
                        metric=col,
                        policy=ref,
                        baseline=other,
                        n=len(diff),
                        delta=m,
                        lo=l,
                        hi=h,
                        lower=int((diff < 0).sum()),
                        higher=int((diff > 0).sum()),
                        tied=int((diff == 0).sum()),
                    )
                )
    assert len(out) == 136
    df.to_csv(P / "closed.csv", index=False)
    df.groupby(["arm", "method"])[cols].mean().to_csv(P / "closed_means.csv")
    write(P / "closed_diff.csv", out)


if __name__ == "__main__":
    if "SLOT" in os.environ:
        worker(int(os.environ["SLOT"]))
    else:
        report()
