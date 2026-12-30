"""Independent checks of split isolation, decisions, verification and endpoints."""

import csv
import numpy as np
import pandas as pd
from intervals import ci
from library import P, C, params
from metrics import write


def verify(n):
    path = C / f"verify-{n}.csv"
    if not path.exists():
        return
    g = pd.read_csv(path)
    if "mean" not in set(g.policy):
        return
    assert len(g) == 192 * 3 * 2 * 3 * 4
    assert (g.used <= g.budget).all() and (g.used > 0).all()
    assert not g.duplicated(["i", "mode", "policy", "score", "budget"]).any()
    assert (g.early == (g.used < g.budget)).all()
    cal = pd.read_csv(C / f"coverage-{n}.csv")
    assert len(cal) == 192 * 3 * 4 and not cal.duplicated(["i", "mode", "target"]).any()
    assert set(cal.i) == set(range(192, 384))
    group = ["split", "mode", "target"]
    cal.groupby(group).agg(
        n=("i", "size"), coverage=("covered", "mean"), width=("width", "mean")
    ).to_csv(P / f"coverage_all-{n}.csv")
    g.groupby(["split", "mode", "score", "policy", "budget"]).agg(
        n=("i", "size"),
        mean_checks=("used", "mean"),
        calls=("calls", "mean"),
        early=("early", "mean"),
        regret=("regret", "mean"),
        certificate=("certificate", "mean"),
        violation=("violation", "mean"),
    ).to_csv(P / f"verification_all-{n}.csv")
    result = []
    for (split, mode, score, budget), z in g.groupby(
        ["split", "mode", "score", "budget"]
    ):
        for method in ["random", "mean"]:
            for metric in ["regret", "calls", "early"]:
                M = z.pivot(index="i", columns="policy", values=metric)
                diff = M.upper - M[method]
                assert not diff.isna().any()
                m, lo, hi = ci(diff)
                result.append(
                    dict(
                        system=n,
                        split=split,
                        mode=mode,
                        score=score,
                        budget=budget,
                        metric=metric,
                        upper=M.upper.mean(),
                        reference=method,
                        ref=M[method].mean(),
                        n=len(diff),
                        diff=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(P / f"ordering-{n}.csv", result)


def check_feedback():
    f = pd.read_csv(P / "feedback.csv")
    assert len(f) == 128 * 9 * 4
    assert set(f.i) == set(range(128))
    for (i, arm), rows in f.groupby(["i", "method"]):
        seen = []
        for r in rows.sort_values("count").itertuples():
            ids = list(map(int, r.ids.split()))
            assert len(ids) == r.count + 1 == len(set(ids))
            assert ids[0] == 0 and min(ids) >= 0 and max(ids) <= 32
            if arm != "fixed" or r.count != 2:
                assert ids[: len(seen)] == seen
            seen = ids
    a = f[(f.method == "adaptive") & (f["count"] == 4)].sort_values("i")
    b = f[(f.method == "frozen") & (f["count"] == 4)].sort_values("i")
    assert np.array_equal(a.i, b.i)
    same = a.ids.values == b.ids.values
    assert np.allclose(a.mae.values[same], b.mae.values[same])
    delta = a.mae.values - b.mae.values
    idx = np.random.default_rng(161).integers(len(delta), size=(5000, len(delta)))
    lo, hi = np.percentile(delta[idx].mean(1), [2.5, 97.5])
    ref = pd.read_csv(P / "feedback_vs_frozen.csv").query(
        "count==4 and comparator=='adaptive' and metric=='mae'"
    )
    np.testing.assert_allclose(
        ref[["difference", "lo", "hi"]].values[0], [delta.mean(), lo, hi], atol=1e-12
    )
    from feedback import new_center

    original = {tuple(params("hh", j)[0]) for j in range(384)}
    assert not original.intersection(tuple(new_center(j)[0]) for j in range(128))
    write(
        P / "feedback_audit.csv",
        [
            dict(
                n=len(a),
                different=int(sum(~same)),
                adaptive=a.mae.mean(),
                frozen=b.mae.mean(),
                delta=delta.mean(),
                lo=lo,
                hi=hi,
                passed=int(hi < 0),
            )
        ],
    )


def counts():
    files = [
        "ceiling-*",
        "paired-*",
        "budgetdiff-*",
        "ordering-*",
        "feedback_vs_*",
        "hh-diff",
        "hh-selection",
        "masked_diff",
        "reserve_diff",
        "closed_diff",
        "band_diff",
        "cert_diff-*",
        "mouse_diff",
        "reference_pairs",
        "gate",
        "factor",
        "incremental",
        "matched-*",
        "conditional-*",
    ]
    rows = []
    for stem in files:
        for f in sorted(P.glob(stem + ".csv")):
            with f.open() as g:
                count = sum(1 for r in csv.DictReader(g))
            rows.append(dict(file=f.name, rows=count))
    write(P / "comparison_counts.csv", rows)


if __name__ == "__main__":
    for n in ["lv", "heat", "hh", "hnn"]:
        verify(n)
    if (P / "feedback_vs_fixed.csv").exists():
        check_feedback()
    from evidence import rank, mouse

    rank()
    if (P / "mouse_diff.csv").exists():
        mouse()
    import runpy
    runpy.run_path(str(P / "action_audit.py"),run_name="__main__")
    counts()
