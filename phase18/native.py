from common18 import *
from collections import defaultdict


def collect(group):
    import h5py

    checks = {}
    with open(P / f"{group}_sweep_quality.csv") as f:
        for row in csv.DictReader(f):
            checks[(int(row["cell"]), row["sweep"])] = row
    rows = []
    for r, z in cells(group):
        d = r["donor"]
        i = r["cell"]
        dest = C / f"native{d}.csv"
        if not dest.exists():
            results = []
            with h5py.File(C / "fresh" / f"{i}.nwb") as f:
                for j in [-2, -1]:
                    k = r["order"][j]
                    rec = checks[(i, k)]
                    rate = int(float(rec["rate"]))
                    onset = round(float(rec["onset_s"]) * rate)
                    bins = (
                        onset
                        + np.rint(np.arange(-15, 113) * rate / 2000).astype(int)
                        - 1
                    )
                    x = (
                        f["acquisition/timeseries/" + k + "/data"][
                            bins[0] : bins[-1] + 1
                        ].astype(float)
                        * 1000
                    )
                    np.testing.assert_allclose(
                        x[bins - bins[0]], z["y"][j, :128], atol=1e-6, rtol=0
                    )
                    t = spikes(x) * 1000 / rate
                    q = spikes(z["y"][j, :128]) * 0.5
                    results.append(
                        dict(
                            donor=d,
                            cell=i,
                            sweep=k,
                            cohort=group,
                            stratum=r.get("stratum", group),
                            hz=rate,
                            native=len(t),
                            sampled=len(q),
                            times=json.dumps(t.tolist()),
                            binned=json.dumps(q.tolist()),
                        )
                    )
            write(dest, results)
        with dest.open() as f:
            rows.extend(csv.DictReader(f))
    return rows


def analyze():
    import pandas as pd
    from scoring import match

    result = []
    summary = []
    rec = pd.read_csv(P / "native_events.csv").set_index(["donor", "sweep"])
    for group in ["fresh", "historical", "shift"]:
        g = pd.concat(
            [pd.read_csv(P / f"{m}_{group}_scores.csv") for m in ["neural", "overlay"]]
        ).set_index(["donor", "sweep", "model"])
        for r, z in cells(group):
            d = r["donor"]
            with np.load(C / f"check{d}.npz") as f:
                for j in [-2, -1]:
                    k = r["order"][j]
                    row = rec.loc[(d, k)]
                    for m in [
                        "gated",
                        "fitted",
                        "direct",
                        "adex",
                        "overlay_near",
                        "overlay_adex",
                    ]:
                        pred = spikes(f[m + "_128"][j]) * 0.5
                        score = g.loc[(d, k, m)]
                        assert len(pred) == score.pred and score["count"] == row.sampled
                        for grid, events in [
                            ("sampled", row.binned),
                            ("native", row.times),
                        ]:
                            true = np.array(json.loads(events))
                            n = len(pred) + len(true)
                            out = dict(
                                cohort=group,
                                donor=d,
                                sweep=k,
                                stratum=row.stratum,
                                model=m,
                                grid=grid,
                                rmse=score.rmse,
                                rel=score.rel,
                                pred=len(pred),
                                true=len(true),
                                mae=abs(len(true) - len(pred)),
                            )
                            for tol in [0.5, 1, 2, 5]:
                                out["f" + str(tol)] = (
                                    2 * match(true, pred, tol) / n if n else np.nan
                                )
                                if grid == "sampled":
                                    np.testing.assert_allclose(
                                        out["f" + str(tol)],
                                        score["f" + str(tol)],
                                        atol=1e-9,
                                    )
                            result.append(out)
    g = pd.DataFrame(result)
    write(P / "native_scores.csv", result)
    for (s, m, grid), a in g.groupby(["stratum", "model", "grid"]):
        b = a.groupby("donor")[["rmse", "rel", "mae", "f0.5", "f1", "f2", "f5"]].mean()
        pos = a.true > 0
        pred = a.pred > 0
        n = sum(pos) + sum(pred)
        q = rec[rec.stratum == s]
        summary.append(
            dict(
                stratum=s,
                model=m,
                grid=grid,
                n=len(a),
                donors=len(b),
                different_count=sum(q.native != q.sampled),
                different_occurrence=sum((q.native > 0) != (q.sampled > 0)),
                spiking=sum(pos),
                missed=sum(pos & ~pred),
                both_silent=sum(~pos & ~pred),
                occurrence_f1=2 * sum(pos & pred) / n if n else np.nan,
                **b.mean().to_dict(),
            )
        )
    write(P / "native_summary.csv", summary)


if sys.argv[1] == "collect":
    write(
        P / "native_events.csv",
        sum([collect(g) for g in ["fresh", "historical", "shift"]], []),
    )
else:
    analyze()
