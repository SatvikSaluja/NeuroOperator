from base19 import *


def run():
    out = []
    oracles = []
    for r, z in cells("fresh"):
        d = r["donor"]
        with np.load(old / f"check{d}.npz") as f:
            for j in [-2, -1]:
                v = z["y"][j, :128]
                t = np.arange(len(v))
                a = spikes(v)
                dist = (
                    np.min(abs(t[:, None] - a), 1) if len(a) else np.full(len(v), 999)
                )
                near = a[np.argmin(abs(t[:, None] - a), 1)] if len(a) else t + 999
                delta = t - near
                mask = (delta >= -4) & (delta <= 10)
                regions = np.full(len(v), "subthreshold", object)
                if len(a) > 1:
                    regions[(t > a[0]) & (t < a[-1])] = "interspike"
                for lo, hi, key in [
                    (-4, -2, "pre_spike"),
                    (-1, 0, "onset"),
                    (1, 2, "peak"),
                    (3, 5, "fall"),
                    (6, 10, "AHP"),
                ]:
                    regions[(delta >= lo) & (delta <= hi)] = key
                regions[:16] = "baseline"
                for m in ["fitted", "gated", "adex", "overlay_near", "overlay_adex"]:
                    pred = f[m + "_128"][j]
                    b = spikes(pred)
                    unused = set(b.tolist())
                    e = (pred - v) ** 2
                    meta = dict(donor=d, sweep=r["order"][j], model=m)
                    for name in np.unique(regions):
                        keep = regions == name
                        out.append(
                            dict(
                                **meta,
                                region=name,
                                n=keep.sum(),
                                sse=e[keep].sum(),
                                total=e.sum(),
                                oracle_rmse=np.sqrt(e[~keep].sum() / 128),
                            )
                        )
                    parts = dict(
                        baseline=e[:16].sum(),
                        missed=0,
                        timing=0,
                        amplitude=0,
                        width=0,
                        shape=0,
                    )
                    used = t < 16

                    def prop(trace, k):
                        ix = np.arange(max(0, k - 4), min(128, k + 11))
                        base = trace[ix[0]]
                        peak = max(trace[ix])
                        return (
                            base,
                            max(0.01, peak - base),
                            max(1, sum(trace[ix] > (base + peak) / 2)),
                        )

                    for i in a:
                        ids = (near == i) & mask & ~used
                        used |= ids
                        candidates = sorted(
                            (abs(i - l), l) for l in unused if abs(i - l) <= 10
                        )
                        if not candidates:
                            parts["missed"] += e[ids].sum()
                            continue
                        _, k = candidates[0]
                        unused.remove(k)
                        x = t[ids] - i
                        target = v[ids]
                        u, A, w = prop(v, i)
                        o, B, h = prop(pred, k)
                        shifted = np.interp(k + x, t, pred)
                        scaled = o + (shifted - o) * A / B
                        warped = o + (np.interp(k + x * h / w, t, pred) - o) * A / B
                        s0, s1, s2, s3 = (
                            e[ids].sum(),
                            *(
                                sum((q - target) ** 2)
                                for q in [shifted, scaled, warped]
                            ),
                        )
                        parts["timing"] += s0 - s1
                        parts["amplitude"] += s1 - s2
                        parts["width"] += s2 - s3
                        parts["shape"] += s3
                    extra = np.zeros(len(t), bool)
                    for l in unused:
                        extra |= (t >= l - 4) & (t <= l + 10)
                    parts["false_spike"] = e[extra & ~used].sum()
                    parts["background"] = e[~extra & ~used].sum()
                    np.testing.assert_allclose(sum(parts.values()), e.sum(), atol=1e-7)
                    oracles.append(dict(**meta, total=e.sum(), **parts))
    write(P / "regions.csv", out)
    write(P / "components.csv", oracles)
    g = pd.DataFrame(out)
    b = pd.DataFrame(oracles)
    summary = []
    for m, z in g.groupby("model"):
        total = b[b.model == m].total.sum()
        for name, v in z.groupby("region"):
            rest = z[z.region != name].groupby(["donor", "sweep"]).sse.sum()
            summary.append(
                dict(
                    model=m,
                    region=name,
                    n=v.n.sum(),
                    fraction=v.n.sum() / z.n.sum(),
                    share=v.sse.sum() / total,
                    oracle=np.sqrt(rest / 128).groupby("donor").mean().mean(),
                )
            )
    write(P / "regions_summary.csv", summary)
    a = b.groupby("model").sum(numeric_only=True)
    a.drop(columns=["total", "donor"]).div(a.total, axis=0).to_csv(
        P / "components_summary.csv"
    )


if __name__ == "__main__":
    run()
