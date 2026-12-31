from test19 import *
from active import predict as point
from passive import baseline


@t.no_grad()
def generate(r, z, scope, nets):
    a, y = z["a"], z["y"]
    d = r["donor"]
    dest = C / f"window{d}.csv"
    if dest.exists():
        return pd.read_csv(dest)
    rows = []
    b = baseline(y)
    for h in H[:-2] + [2048, y.shape[1]]:
        guard()
        _, params = active(a[:3], y[:3], a[-2:], b[-2:], h)
        tuned = next(v for v in params if v["model"] == "adex")
        if h == 128:
            early = tuned
        for u in sorted(set([128, h])):
            prm = early if u == 128 else tuned
            g, tau, R = rc(a[:3], y[:3], u, h)
            quiet = y[:3, :u].max(1) < 0
            gs = rc(a[:3][quiet], y[:3][quiet], u, h)[0] if quiet.any() else g
            for j in [-2, -1]:
                q = a[j]
                i = np.argmin(abs(a[:3] - q))
                near = y[i, :u] - b[i]
                idx = np.arange(h)
                if h > u:
                    near = np.pad(near, (0, h - u), mode="edge") * np.exp(
                        -np.maximum(0, idx - 2015) * 0.5 / tau
                    )
                x = np.stack(
                    np.broadcast_arrays(
                        q * (idx < 2016),
                        np.minimum(1, idx / 128),
                        (b[j] + 70) / 20,
                        q * g / 20,
                        tau / 30,
                        R / 200,
                        q * gs / 20,
                        a[:3][quiet].max(initial=0),
                        a[:3][~quiet].min(initial=1.5),
                        q - a[i],
                        near / 20,
                    ),
                    -1,
                )
                X = t.Tensor(x)[None]
                netp = np.mean([net(X)[0][0].numpy() * 20 + b[j] for net in nets], 0)
                adex = point(
                    1,
                    h,
                    q,
                    b[j],
                    tau,
                    R,
                    (prm["threshold"], prm["scale"], prm["option"]),
                )
                for m, v in [("RC", b[j] + q * g), ("MSE", netp), ("AdEx", adex)]:
                    for st in [0, u] if u < h else [0]:
                        ref = y[j, st:h]
                        p = v[st:h]
                        s = measure(ref, p)

                        def adapt(trace):
                            isi = np.diff(spikes(trace))
                            return (
                                int(isi[-1] > 1.2 * isi[0]) if len(isi) >= 2 else np.nan
                            )

                        rows.append(
                            dict(
                                scope=scope,
                                donor=d,
                                sweep=r["order"][j],
                                window="full" if h == y.shape[1] else str(h // 2),
                                ms=h / 2,
                                fit="matched" if h == u else "short",
                                section="future" if st else "whole",
                                model=m,
                                rate_error=2000 * s["count_mae"] / (h - st),
                                adapt_error=abs(adapt(ref) - adapt(p)),
                                peak=max(abs(ref - p)),
                                **s,
                            )
                        )
    write(dest, rows)
    return pd.read_csv(dest)


def main():
    if sys.argv[1] != "score":
        nets = [loadnet(JOBS[0], s) for s in SEEDS]
        groups = split()
        for r, z in groups["cal"][int(sys.argv[1]) :: 2]:
            generate(r, z, "cal", nets)
        for r, z in groups["evaluation"][int(sys.argv[1]) :: 2]:
            generate(r, z, "evaluation", nets)
        return
    sp = pd.read_csv(P / "split.csv").query("role in ['cal','evaluation']")
    g = pd.concat([pd.read_csv(C / f"window{d}.csv") for d in sp.donor])
    assert g.donor.nunique() == 76
    g.to_csv(P / "windows.csv", index=False)
    out = []
    for key, a in g.groupby(["window", "fit", "section", "model"]):
        q = np.sort(a[a.scope == "cal"].groupby("donor").peak.max())[27]
        b = a[a.scope == "evaluation"]
        for label, z in [
            ("all", b),
            ("silent", b[b["count"] == 0]),
            ("spiking", b[b["count"] > 0]),
        ]:
            if not len(z):
                continue
            table = z.groupby("donor")[
                [
                    "rmse",
                    "rel",
                    "sub",
                    "latency",
                    "count_mae",
                    "rate_error",
                    "adapt_error",
                    "f0.5",
                    "f1",
                    "f2",
                    "f5",
                ]
            ].mean()
            pos = z["count"] > 0
            pred = z.pred > 0
            out.append(
                dict(
                    window=key[0],
                    fit=key[1],
                    section=key[2],
                    model=key[3],
                    group=label,
                    donors=len(table),
                    sweeps=len(z),
                    **table.mean().to_dict(),
                    occurrence=division(2 * sum(pos & pred), sum(pos) + sum(pred)),
                    adapt_support=z.adapt_error.count(),
                    width=2 * q,
                    coverage=(z.groupby("donor").peak.max() <= q).mean(),
                )
            )
    write(P / "windows_summary.csv", out)


if __name__ == "__main__":
    main()
