"""Scheduled interventions, receptor controls, gain contrasts and identifiability."""

import numpy as np
from stats5 import read, write, effects, weights, limits, squared
from protocol import locked
from assay import LOCAL


def check(s="final"):
    table = locked()
    result = []
    paired = []
    geom = []
    smooth = []
    assign = []

    def outcome(key, models=None, n=64):
        _, y, z, _ = read(s, key, models=models, n=n)
        return dict(HNN=y, **{name: q.mean(0) for name, q in z.items()})

    y = outcome("base")

    def report(name, q, h=None):
        ref = q["HNN"]
        for model in q:
            if model == "HNN":
                continue
            for layer, kind in [(None, "sum"), (0, "L2"), (1, "L5")]:
                select = lambda x: x.sum(1) if layer is None else x[:, layer]
                predicted = select(q[model])
                truth = select(ref)
                data = effects(predicted, truth)
                result.append(
                    dict(
                        intervention=name,
                        model=model,
                        layer=kind,
                        h=h,
                        n=len(ref),
                        **data,
                    )
                )
                if name == "swap" and layer is None:
                    for j, (a, b) in enumerate(zip(predicted, truth)):
                        denom = np.linalg.norm(a) * np.linalg.norm(b)
                        assign.append(
                            dict(
                                model=model,
                                i=j,
                                true_change=np.linalg.norm(b),
                                predicted_change=np.linalg.norm(a),
                                cosine=a @ b / denom if denom > 1.0e-21 else None,
                                abs_change_error=np.linalg.norm(a - b),
                            )
                        )
        for a, b in [
            ("D20net", "D20"),
            ("D20shift", "D20net"),
            ("gainloss", "paired"),
            ("mid8net", "mid8"),
            ("mid8net", "P4"),
            ("P4", "P3"),
            ("p54net", "p54"),
            ("F20net", "F20"),
            ("F20net", "P4"),
            ("Fvarnet", "Fvar"),
            ("F10net", "F10"),
        ]:
            if a in q and b in q:
                w = weights(len(ref))
                refsq = squared(ref.sum(1))

                def score(z):
                    sq = squared((z - ref).sum(1))
                    return (sq.sum() / refsq.sum()) ** 0.5, (
                        (w @ sq) / (w @ refsq).clip(1.0e-30)
                    ) ** 0.5

                aa, za = score(q[a])
                bb, zb = score(q[b])
                low, high = limits(za - zb)
                paired.append(
                    dict(
                        intervention=name,
                        h=h,
                        n=len(ref),
                        candidate=a,
                        control=b,
                        difference=aa - bb,
                        low=low,
                        high=high,
                    )
                )

    for v in ["swap", "nmda", "gabab"]:
        d = outcome(v)
        report(v, {k: r - y[k] for k, r in d.items()})
    central = None
    for h in [0.04, 0.01, 0.0025]:
        J = {}
        full = h == 0.04
        models = None if full else LOCAL
        for j, g in enumerate("ab"):
            tag = lambda sign: (
                g + (("+" if sign == 1 else "-") if full else f"{h * sign:+g}")
            )
            a, b = [
                outcome(tag(sign), models, n=64 if full else 32) for sign in (1, -1)
            ]
            d = {k: (a[k] - b[k]) / (2 * h) for k in a}
            J[g] = d
            report(["exc", "inh"][j], d, h)
            if not full:
                for k in d:
                    previous = central[g][k][:32]
                    smooth.append(
                        dict(
                            gain=g,
                            h=h,
                            model=k,
                            **effects(d[k].sum(1), previous.sum(1)),
                        )
                    )
        if full:
            central = J
        for k in J["a"]:
            z = np.stack([J[g][k] for g in "ab"], -1)
            for label, A in [
                ("L2", z[:, 0]),
                ("L5", z[:, 1]),
                ("aggregate", z.sum(1)),
                ("both", z.reshape(len(z), -1, 2)),
            ]:
                sv = np.linalg.svd(A / 0.001, compute_uv=False)
                threshold = sv[:, 0, None] * 1.0e-7
                # Compare the same sparse observation grid used in the likelihood.
                sub = A.reshape(len(z), -1, 80, 2)[:, :, 20:76:4].reshape(len(z), -1, 2)
                few = np.linalg.svd(sub / 0.001, compute_uv=False)
                geom.append(
                    dict(
                        model=k,
                        h=h,
                        channel=label,
                        n=len(z),
                        large=np.median(sv[:, 0]),
                        small=np.median(sv[:, 1]),
                        full_rank=((sv > threshold).sum(1) == 2).mean(),
                        small_sparse=np.median(few[:, 1]),
                        large_sparse=np.median(few[:, 0]),
                        ratio=np.median(sv[:, 1] / sv[:, 0].clip(1e-24)),
                    )
                )
    shifts = [outcome("cross" + str(j), LOCAL, n=32) for j in range(4)]
    report(
        "interaction",
        {
            k: (shifts[0][k] + shifts[3][k] - shifts[1][k] - shifts[2][k])
            / (4 * 0.04**2)
            for k in shifts[0]
        },
        0.04,
    )
    write("effects.csv", result)
    write("effects_paired.csv", paired)
    write("identifiability.csv", geom)
    write("change_by_assignment.csv", assign)
    write("step_sensitivity.csv", smooth)
    for name in ["P4", "D20net", "mid8net", "F20net", "p54net", "reference"]:
        print(
            name,
            *[
                f"{r['intervention']}={r['rel']:.4g}"
                for r in result
                if r["model"] == name and r["layer"] == "sum" and r["h"] in [0.04, None]
            ],
        )


if __name__ == "__main__":
    check()
