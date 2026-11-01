"""Complete forward cohort, paired error contributions, responses and spike controls."""

import numpy as np
from common import path, atomic
from stats5 import (
    read,
    write,
    compare,
    waveform,
    spike_trajectory,
    rel,
    ci,
)
from protocol import STEPS, ADAPT, RESULT, locked, MAIN
from residuals import profile


def forward():
    library = locked()
    allrows = []
    pairs = []
    per_seed = []
    case = []
    residual = {}
    spikes = []
    regimes = []
    comparisons = MAIN + [
        ("C20cell", "C20"),
        ("C20long", "C20cell"),
        ("patch", "grid"),
        ("D20net", "D20linear"),
        ("D20net", "D20small"),
        ("gainloss", "paired"),
        ("D20shift", "D20net"),
        ("D20shiftShort", "D20one"),
        ("mid8net", "D20net"),
        ("P4", "P3"),
    ]
    comparisons.extend(
        [
            ("F20", "D20"),
            ("F20net", "D20net"),
            ("Fvar", "mid8"),
            ("Fvarnet", "mid8net"),
            ("F10net", "P4fast"),
        ]
    )
    for m in ["tight8", "mid8", "loose4", "rapid4", "p54", "p57", "F20", "F10", "Fvar"]:
        comparisons.extend([(m + "net", m), (m + "net", m + "linear")])
    comparisons.extend(
        (m, "P4") for m in ["D20net", "D20", "p54", "p54net", "p34", "reference"]
    )
    origins = STEPS + ["D20"] + ADAPT
    for s in ["val", "final", "timing", "extrap", "double"]:
        extra = [t + k for t in ["count_", "spike_"] for k in origins] + [
            "work_" + k for k in ADAPT
        ]
        p, y, members, other = read(s, extra=extra)
        table = {}
        start = 128 if s == "val" else 0
        observed = []
        for i in range(start, start + len(y)):
            with np.load(path(s, i, 40)) as f:
                z = {k: f[k] for k in ("times", "gids")}
                observed.append(spike_trajectory(z))
        t, c = [np.stack(a) for a in zip(*observed)]
        miss = {}
        for k in origins:
            u, h = other["spike_" + k], other["count_" + k]
            hit = np.arange(64) < np.minimum(c, h)[:, :, None]
            ds = abs(u - t)[hit]
            miss[k] = abs(c - h).sum(1)
            work = None
            if k in ADAPT:
                w = other["work_" + k].sum(-1)
                assert w.shape == (len(y), 24)
                work = (
                    w @ np.array([1] * 3 + [27] * 9 + [1] * 3 + [50] * 9) / (3200 * 699)
                ).mean()
            spikes.append(
                dict(
                    split=s,
                    source=k,
                    n=len(c),
                    wrong_count=(miss[k] > 0).sum(),
                    unmatched=miss[k].sum(),
                    matched=hit.sum(),
                    shifted=(ds > 1.0e-6).sum(),
                    matched_mean_abs_ms=ds.mean(),
                    matched_max_abs_ms=ds.max(),
                    fraction_segment_steps=work,
                )
            )
        for name, a in members.items():
            z = a.mean(0)
            metrics = waveform(z, y)
            table[name] = metrics
            e = metrics["rel"]
            assert np.isfinite(np.stack(list(metrics.values()))).all()
            row = dict(
                split=s,
                method=name,
                n=len(y),
                **compare(e),
                q50=np.median(e),
                q90=np.quantile(e, 0.9),
                q99=np.quantile(e, 0.99),
                maximum=e.max(),
                worst_index=int(e.argmax() + start),
                under02=(e < 0.02).mean(),
                under05=(e < 0.05).mean(),
                under20=(e < 0.2).mean(),
            )
            row.update({k: v.mean() for k, v in metrics.items() if k != "rel"})
            allrows.append(row)
            if len(a) > 1:
                for j, v in enumerate(a):
                    per_seed.append(
                        dict(
                            split=s,
                            method=name,
                            seed=[11, 29, 67][j],
                            **compare(rel(v.sum(1), y.sum(1))),
                        )
                    )
            if s == "final":
                residual[name] = profile(z, y, p)
                for i in range(len(y)):
                    case.append(
                        dict(method=name, i=i, **{k: v[i] for k, v in metrics.items()})
                    )
                for group, ids in [
                    ("exc_low", p[:, 0] < 1),
                    ("exc_high", p[:, 0] >= 1),
                    ("inh_low", p[:, 1] < 1),
                    ("inh_high", p[:, 1] >= 1),
                    ("short_gap", (p[:, 3] - p[:, 2]) < 26),
                    ("long_gap", (p[:, 3] - p[:, 2]) >= 26),
                ]:
                    regimes.append(
                        dict(method=name, group=group, n=ids.sum(), **compare(e[ids]))
                    )
                source = library[name]["source"]
                if source in miss:
                    diff = ((z - y).sum(1) ** 2).sum(1)
                    for group, ids in [
                        ("spikes_matched", miss[source] == 0),
                        ("spikes_mismatched", miss[source] > 0),
                    ]:
                        if ids.any():
                            residual[name][group] = dict(
                                n=int(ids.sum()),
                                rel=e[ids].mean(),
                                energy=diff[ids].sum() / diff.sum(),
                            )
        for a, b in dict.fromkeys(comparisons):
            for item in [
                "rel",
                "upper",
                "deep",
                "power",
                "latency",
                "peak",
                "velocity",
                "xphase",
            ]:
                diff = table[a][item] - table[b][item]
                primary = (a, b) in MAIN and item == "rel" and s == "final"
                l, h = ci(diff, 0.0125) if primary else (None, None)
                pairs.append(
                    dict(
                        split=s,
                        candidate=a,
                        control=b,
                        metric=item,
                        n=len(diff),
                        **compare(diff),
                        favorable=(diff < 0).mean(),
                        primary=int(primary),
                        family_low=l,
                        family_high=h,
                    )
                )
        print(
            s,
            " ".join(
                k + "=%.6g" % table[k]["rel"].mean()
                for k in [
                    "C20",
                    "P4",
                    "D20",
                    "D20net",
                    "D20shift",
                    "mid8",
                    "mid8net",
                    "p54",
                    "p54net",
                    "tight8",
                    "p34",
                    "reference",
                ]
            ),
            flush=True,
        )
    for name, rows in [
        ("forward", allrows),
        ("paired", pairs),
        ("members", per_seed),
        ("casewise", case),
        ("regimes", regimes),
        ("spikes", spikes),
    ]:
        write(name + ".csv", rows)
    atomic(RESULT / "residuals.json", residual)


if __name__ == "__main__":
    forward()
