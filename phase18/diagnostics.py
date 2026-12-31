from scoring import *
from passive import rc, baseline
from itertools import product, combinations
from sklearn.metrics import roc_auc_score, average_precision_score


def passive_uncertainty():
    rows = []
    summary = []
    for group in ["phase16", "fresh"]:
        for r, z in cells(group):
            a, y = z["a"], z["y"]
            d = r["donor"]
            p = rc(a[:3], y[:3], 128, 128)[0]
            samples = [
                rc(a[i], y[i], 128, 128) for i in map(list, product(range(3), repeat=3))
            ]
            g, t, rin = map(np.array, zip(*samples))
            for j in [-2, -1]:
                err = abs(y[j, :128] - y[j, :15].mean() - a[j] * p)
                scale = 1 + a[j] * g.std(0)
                rows.append(
                    dict(
                        group=group,
                        donor=d,
                        sweep=r["order"][j],
                        tau_sd=t.std(),
                        R_sd=rin.std(),
                        constant=max(err),
                        bootstrap=max(err / scale),
                        mean_scale=scale.mean(),
                    )
                )
    a = pd.DataFrame(rows)
    write(P / "bootstrap.csv", rows)
    for k in ["constant", "bootstrap"]:
        q = float(np.sort(a[a.group == "phase16"].groupby("donor")[k].max())[57])
        b = a[a.group == "fresh"]
        summary.append(
            dict(
                model="fitted",
                scale=k,
                q=q,
                mean_width=2 * q * (b.mean_scale.mean() if k == "bootstrap" else 1),
                donor_coverage=(b.groupby("donor")[k].max() <= q).mean(),
                sweep_coverage=(b[k] <= q).mean(),
            )
        )
    write(P / "bootstrap_summary.csv", summary)


def decompose(group):
    rows = []
    strata = []
    paired = []
    qc = pd.read_csv(
        P
        / ("sweep_quality.csv" if group == "phase16" else group + "_sweep_quality.csv"),
        keep_default_na=False,
    )
    for r, z in cells(group):
        d = r["donor"]
        a, y = z["a"], z["y"]
        with np.load(C / f"neural{d}.npz") as f:
            for j in [-2, -1]:
                loc = qc[(qc.cell == r["cell"]) & (qc.sweep == r["order"][j])].iloc[0]
                v = y[j, :128]
                mask = np.zeros(128, bool)
                for i in np.where((v[:-1] < 0) & (v[1:] >= 0))[0] + 1:
                    mask[max(i - 4, 0) : i + 11] = True
                b = v[:15].mean()
                th = [a[i] for i in range(3) if max(y[i, :128]) >= 0]
                for m in ["gated", "fitted", "adex", "direct", "gru", "fno", "linear"]:
                    pred = f[m][j]
                    e = pred - v
                    rows.append(
                        dict(
                            donor=d,
                            sweep=r["order"][j],
                            model=m,
                            stratum=r.get("stratum", group),
                            threshold="missing"
                            if not th
                            else "near"
                            if abs(a[j] - min(th)) <= 0.05
                            else "below"
                            if a[j] < min(th)
                            else "above",
                            proximal=int(abs(a[:3] - a[j]).min() <= 0.05),
                            flag=int(bool(loc["flags"])),
                            conflict=int("layer_conflict" in loc["flags"]),
                            high=int(a[j] > 0.2),
                            spike=int(mask.any()),
                            rest=b,
                            bias=e.mean(),
                            rmse=np.mean(e**2) ** 0.5,
                            rel=np.std(e) / max(1e-12, np.std(v)),
                            early=np.mean(e[16:64] ** 2) ** 0.5,
                            late=np.mean(e[64:] ** 2) ** 0.5,
                            masked_sse=(e[mask] ** 2).sum(),
                            total_sse=(e**2).sum(),
                            masked_n=mask.sum(),
                        )
                    )
    g = pd.DataFrame(rows)
    write(P / f"partition_{group}.csv", rows)
    a = pd.read_csv(P / f"neural_{group}_scores.csv")
    v = g.merge(a, on=["donor", "sweep", "model"], validate="1:1")
    assert len(v) == len(g)
    np.testing.assert_allclose(v.rmse_x, v.rmse_y, atol=1e-10)
    np.testing.assert_allclose(v.rel_x, v.rel_y, atol=1e-10)
    for key in [
        "stratum",
        "spike",
        "proximal",
        "flag",
        "conflict",
        "high",
        "threshold",
    ]:
        for (level, m), b in g.groupby([key, "model"]):
            z = b.groupby("donor")[["bias", "rmse", "rel", "early", "late"]].mean()
            strata.append(
                dict(
                    key=key,
                    level=level,
                    model=m,
                    donors=len(z),
                    sweeps=len(b),
                    **z.mean().to_dict(),
                    sse_fraction=b.masked_sse.sum() / b.total_sse.sum(),
                    sample_fraction=b.masked_n.sum() / (128 * len(b)),
                )
            )
    write(P / f"strata_{group}.csv", strata)
    for label, frame in g.groupby("stratum"):
        table = frame.groupby(["donor", "model"]).rmse.mean().unstack()
        for m in table.columns:
            if m == "fitted":
                continue
            dif = (table[m] - table.fitted).values
            lo, hi = np.quantile(
                np.random.default_rng(18001).choice(dif, (10000, len(dif))).mean(1),
                [0.025, 0.975],
            )
            paired.append(
                dict(
                    stratum=label,
                    model=m,
                    reference="fitted",
                    donors=len(dif),
                    wins=sum(dif < 0),
                    diff=dif.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write(P / f"paired_{group}.csv", paired)


def late():
    rows = []
    pairs = []
    for r, z in cells():
        d = r["donor"]
        a, y = z["a"], z["y"]
        for j, k in combinations(range(len(a)), 2):
            if round(a[j] * 1000, 1) == round(a[k] * 1000, 1):
                for n in [128, 2016]:
                    pairs.append(
                        dict(
                            donor=d,
                            first=r["order"][j],
                            second=r["order"][k],
                            ms=n // 2,
                            **stats(y[j, :n], y[k, :n]),
                        )
                    )
        with np.load(C / f"active{d}.npz") as f, np.load(C / f"passive{d}.npz") as p:
            for n in [128, 2016]:
                q = f[f"adex_{n}"]
                b = p[f"fitted_{n}"]
                for j in [-2, -1]:
                    row = dict(
                        donor=d,
                        sweep=r["order"][j],
                        ms=n // 2,
                        disagree=np.mean((q[j] - b[j, :n]) ** 2) ** 0.5,
                    )
                    for k, v in [("active", q[j]), ("passive", b[j, :n])]:
                        rows.append(dict(**row, method=k, **stats(y[j, :n], v)))
    write(P / "repeatability.csv", pairs or [dict(pairs=0)])
    write(P / "disagreement.csv", rows)
    g = pd.DataFrame(rows)
    summary = []
    regime = []
    for (ms, k), a in g.groupby(["ms", "method"]):
        bad = a.rmse > 8
        summary.append(
            dict(
                ms=ms,
                method=k,
                n=len(a),
                bad=bad.sum(),
                auc=roc_auc_score(bad, a.disagree) if bad.nunique() > 1 else np.nan,
                ap=average_precision_score(bad, a.disagree) if bad.any() else np.nan,
            )
        )
    for f in ["active", "passive"]:
        ss = pd.read_csv(P / f"{f}_scores.csv").query(
            "section=='within' and fit in [64,1008]"
        )
        for key in ["regime", "near", "adapt"]:
            for (model, h, level), a in ss.groupby(["model", "fit", key]):
                m = a.groupby("donor")[
                    ["rmse", "rel", "count_mae", "f0.5", "f1", "f2", "f5", "latency"]
                ].mean()
                regime.append(
                    dict(
                        group=key,
                        level=level,
                        model=model,
                        ms=h,
                        n=len(a),
                        donors=len(m),
                        **m.mean().to_dict(),
                    )
                )
    write(P / "by_regime.csv", regime)
    write(P / "late_detection.csv", summary)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        decompose(sys.argv[1])
    else:
        passive_uncertainty()
        late()
        for group in ["phase16", "fresh", "historical"]:
            decompose(group)
