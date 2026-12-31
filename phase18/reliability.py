from neural import *
from sklearn.metrics import roc_auc_score, average_precision_score


def table(group):
    out = []
    for r, z in cells(group):
        a, y = z["a"], z["y"]
        d = r["donor"]
        f = np.load(C / f"neural{d}.npz")
        sd = np.std([f["gated" + str(s)] for s in seeds], axis=0)
        for j in [-2, -1]:
            b = y[j, :15].mean()
            x, l = features(a[:3], y[:3], a[j], b)
            err = abs(y[j, :128] - f["gated"][j])
            base = f["fitted"][j]
            row = dict(
                donor=d,
                cell=r["cell"],
                sweep=r["order"][j],
                spiking=int(len(spikes(y[j, :128])) > 0),
                rmse=np.sqrt(np.mean(err**2)),
                sd=sd[j].mean(),
                distance=min(abs(a[:3] - a[j])),
                mismatch=l,
                deviation=np.mean(abs(base - f["gated"][j])),
                peak=max(abs(base - b)),
            )
            for label, v in [
                ("constant", 1),
                ("ensemble", 1 + sd[j]),
                ("residual", 1 + l),
            ]:
                row["score_" + label] = max(err / v)
                row["scale_" + label] = np.mean(v)
            out.append(row)
        f.close()
    return pd.DataFrame(out)


modes = ["constant", "ensemble", "residual"]
lock = P / "calibration.json"
if sys.argv[1] == "lock":
    a = table("phase16")
    assert len(a) == 126
    q = {k: float(np.sort(a.groupby("donor")["score_" + k].max())[57]) for k in modes}
    a.to_csv(P / "calibration.csv", index=False)
    if lock.exists():
        np.testing.assert_allclose(
            list(q.values()), list(json.load(open(lock)).values()), atol=1e-5
        )
    else:
        lock.write_text(json.dumps(q, indent=2))
else:
    group = sys.argv[2] if len(sys.argv) > 2 else "fresh"
    prefix = "" if group == "fresh" else group + "_"
    q = json.load(open(lock))
    a = table(group)
    a.to_csv(P / f"{prefix}risk.csv", index=False)
    coverage = []
    detection = []
    for label, b in [
        ("all", a),
        ("silent", a[a.spiking == 0]),
        ("spiking", a[a.spiking == 1]),
    ]:
        for k in modes:
            hit = b["score_" + k] <= q[k]
            d = hit.groupby(b.donor).all()
            coverage.append(
                dict(
                    group=label,
                    scaling=k,
                    donors=len(d),
                    n=len(b),
                    donor_hits=d.sum(),
                    donor_coverage=d.mean(),
                    error=d.mean() - 0.90,
                    sweep_coverage=hit.mean(),
                    mean_width=2 * q[k] * b["scale_" + k].mean(),
                )
            )
        for k in ["sd", "distance", "mismatch", "deviation", "peak"]:
            bad = b.rmse > 8
            for i in range(1, 11):
                keep = b.nsmallest(int(np.ceil(len(b) * i / 10)), k, keep="all")
                detection.append(
                    dict(
                        group=label,
                        score=k,
                        failures=bad.sum(),
                        n=len(b),
                        auc=roc_auc_score(bad, b[k]) if bad.nunique() > 1 else np.nan,
                        ap=average_precision_score(bad, b[k]) if bad.any() else np.nan,
                        worst_decile=b.rmse.nlargest(int(np.ceil(len(b) / 10))).mean(),
                        target=i / 10,
                        retained=len(keep),
                        risk=keep.rmse.mean(),
                    )
                )
    write(P / f"{prefix}coverage.csv", coverage)
    write(P / f"{prefix}detection.csv", detection)
