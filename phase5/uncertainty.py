"""Aggregate simultaneous conformal bands and deployment-risk diagnostics."""

import json
import numpy as np
from scipy.stats import rankdata, spearmanr
from protocol import locked, ARCHIVE
from risk import RISK
from stats5 import read, write, rel, compare

UNCERTAIN = [
    "P2event",
    "C20cell",
    "D20net",
    "D20shift",
    "mid8net",
    "F20net",
    "F10net",
    "Fvarnet",
    "p54net",
    "p57net",
]
MODELS = UNCERTAIN + RISK + ["reference"]


def factors(z, score):
    """Scale functions available without the future fine target."""
    names = [("constant", np.ones(z.shape[1:]))]
    if len(z) > 1:
        names.append(("ensemble", z.std(0, ddof=1) + 5.0e-6))
    if score is not None:
        names.append(("state", np.broadcast_to(score[:, None], z.shape[1:])))
    return names


def order_statistic(errors, q):
    k = int(np.ceil((len(errors) + 1) * q))
    if k > len(errors):
        return np.inf
    return np.partition(errors, k - 1)[k - 1]


def diagnostics(risk, err):
    # Failure threshold fixed at 0.05, no label-based tuning.
    bad = err > 0.05
    n1 = int(bad.sum())
    n0 = len(err) - n1
    auc = (
        (rankdata(risk)[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 * n0 else None
    )
    s = np.argsort(risk)
    return dict(
        spearman=spearmanr(risk, err).statistic,
        auc=auc,
        failures=n1,
        mean=err.mean(),
        risk50=err[s[: len(s) // 2]].mean(),
        risk75=err[s[: 3 * len(s) // 4]].mean(),
        risk90=err[s[: round(0.9 * len(s))]].mean(),
        aurc=(np.cumsum(err[s]) / np.arange(1, len(err) + 1)).mean(),
    )


def main():
    locked()
    thresholds = json.loads((ARCHIVE / "risk_thresholds.json").read_text())
    scores = {}
    widths = []
    risks = []
    policies = []
    subgroups = []
    crps = []
    levels = [0.5, 0.8, 0.9, 0.95]
    for s in ["cal", "final", "timing", "extrap", "double"]:
        p, ref, z, extra = read(s, models=MODELS, extra=["risk_" + k for k in RISK])
        truth = ref.sum(1)
        for name, a in z.items():
            a = a.sum(2)
            pred = a.mean(0)
            err = rel(pred, truth)
            absolute = abs(pred - truth)
            score = extra.get("risk_" + name)
            for kind, scale in factors(a, score):
                norm = (absolute / scale).max(-1)
                if s == "cal":
                    for q in levels:
                        scores[name, kind, q] = order_statistic(norm, q)
                    continue
                if kind != "constant":
                    risk = scale.mean(1) / np.sqrt((pred**2).mean(1)).clip(1e-12)
                    risks.append(
                        dict(
                            split=s, method=name, scaling=kind, **diagnostics(risk, err)
                        )
                    )
                for q in levels:
                    threshold = scores[name, kind, q]
                    w = scale * threshold
                    hits = absolute <= w
                    simult = hits.all(1)
                    width = 2 * w.mean(1)
                    interval_score = 2 * w + 2 / (1 - q) * np.maximum(absolute - w, 0)
                    widths.append(
                        dict(
                            split=s,
                            method=name,
                            scaling=kind,
                            q=q,
                            cutoff=threshold,
                            n=len(norm),
                            coverage=simult.mean(),
                            hits=simult.sum(),
                            pointwise=hits.mean(),
                            width=width.mean(),
                            relative_width=(width / np.ptp(truth, axis=1)).mean(),
                            interval_score=interval_score.mean(),
                        )
                    )
                    if q == 0.9:
                        for label, idx in [
                            ("a_low", p[:, 0] < 1),
                            ("a_high", p[:, 0] >= 1),
                            ("b_low", p[:, 1] < 1),
                            ("b_high", p[:, 1] >= 1),
                            ("peak_below_.006", abs(truth).max(1) < 0.006),
                            ("peak_above_.006", abs(truth).max(1) >= 0.006),
                        ]:
                            if idx.any():
                                subgroups.append(
                                    dict(
                                        split=s,
                                        method=name,
                                        scaling=kind,
                                        group=label,
                                        n=int(idx.sum()),
                                        coverage=simult[idx].mean(),
                                        width=width[idx].mean(),
                                    )
                                )
            if s == "cal":
                continue
            if len(a) > 1:
                point = abs(a - truth).mean(0) - 0.5 * abs(
                    a[:, None] - a[None, :]
                ).mean((0, 1))
                crps.append(
                    dict(
                        split=s,
                        method=name,
                        finite_ensemble_crps=point.mean(),
                        mae=absolute.mean(),
                        spread=a.std(0, ddof=1).mean(),
                    )
                )
            if score is not None:
                for q in [80, 90]:
                    fallback = score > thresholds[name]["threshold" + str(q)]
                    result = np.where(fallback[:, None], z["reference"][0].sum(1), pred)
                    er = rel(result, truth)
                    policies.append(
                        dict(
                            split=s,
                            method=name,
                            percentile=q,
                            n=len(err),
                            threshold=thresholds[name]["threshold" + str(q)],
                            retries=fallback.sum(),
                            rate=fallback.mean(),
                            raw=err.mean(),
                            result=er.mean(),
                            worst=er.max(),
                            fallback_only_baseline=err.mean() * (1 - fallback.mean())
                            + fallback.mean()
                            * rel(z["reference"][0].sum(1), truth).mean(),
                            **compare(er - err),
                        )
                    )
    for label, items in [
        ("conformal", widths),
        ("conditional_coverage", subgroups),
        ("risk", risks),
        ("crps", crps),
        ("retries", policies),
    ]:
        write(label + ".csv", items)
    for r in widths:
        if (
            r["split"] == "final"
            and r["q"] == 0.9
            and r["method"] in ["C20cell", "D20net", "mid8net", "Fvar", "p54net"]
        ):
            print(r["method"], r["scaling"], r["coverage"], r["width"])


if __name__ == "__main__":
    main()
