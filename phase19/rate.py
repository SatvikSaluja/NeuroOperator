import sys, numpy as np, json, csv
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, "phase18")
from common18 import write, guard, spikes, cells, C as cache

P = Path("phase19")


def collect():
    import h5py

    meta = {}
    for prefix in ["", "fresh_", "historical_", "shift_"]:
        for row in csv.DictReader(open("phase18/" + prefix + "sweep_quality.csv")):
            meta[int(row["cell"]), row["sweep"]] = row
    windows = []
    flow = []
    for group in ["phase15", "phase16", "fresh", "shift", "historical"]:
        for r, z in cells(group):
            guard()
            c = r["cell"]
            d = r["donor"]
            path = (
                Path(group) / "cache" / f"{c}.nwb"
                if group.startswith("phase")
                else cache / "fresh" / f"{c}.nwb"
            )
            if not path.exists():
                path = cache / "archive" / f"{c}.nwb"
            by = defaultdict(list)
            for j, v in enumerate(z["a"]):
                by[round(v * 1000, 1)].append(j)
            dest = P / f"cache/nr{d}.json"
            if not dest.exists():
                result = []
                pool = []
                with h5py.File(path) as f:
                    for amp, indices in by.items():
                        if len(indices) < 3:
                            continue
                        a = []
                        rates = set()
                        b = z["y"][indices, :128]
                        for j in indices:
                            k = r["order"][j]
                            row = meta[c, k]
                            rate = int(float(row["rate"]))
                            rates.add(rate)
                            t = round(float(row["onset_s"]) * rate)
                            ix = (
                                t
                                - 1
                                + np.rint(np.arange(-15, 113) * rate / 2000).astype(int)
                            )
                            v = (
                                f["acquisition/timeseries/" + k + "/data"][
                                    ix[0] : ix[-1] + 1
                                ].astype(float)
                                * 1e3
                            )
                            np.testing.assert_allclose(
                                v[ix - ix[0]], z["y"][j, :128], atol=1e-6, rtol=0
                            )
                            a.append(v)
                        assert len(rates) == 1
                        info = dict(
                            donor=d, kind=r.get("stratum", "5_spiny"), pA=amp, rate=rate
                        )
                        pool.append(
                            dict(
                                **info,
                                n=len(a),
                                native=int(all(len(spikes(v)) for v in a)),
                                sampled=int(all(len(spikes(v)) for v in b)),
                            )
                        )
                        for grid, arr, hz in [
                            ("native", np.stack(a), rate),
                            ("sampled", b, 2000),
                        ]:
                            if not all(len(spikes(v)) for v in arr):
                                continue
                            for j, y in enumerate(arr):
                                other = np.delete(arr, j, axis=0)
                                times = np.array([spikes(x)[0] for x in other])
                                t = np.arange(len(y))

                                def shift(x, delta):
                                    rest = x[: int(0.0075 * hz)].mean()
                                    return np.interp(
                                        t - delta, t, x, left=rest, right=rest
                                    )

                                ref = spikes(y)
                                mid = round(float(np.median(times)))
                                aligned = np.mean(
                                    [shift(x, mid - i) for x, i in zip(other, times)], 0
                                )
                                jitter = np.mean(
                                    [shift(other[0], i - times[0]) for i in times], 0
                                )
                                for name, p in [
                                    ("unaligned", other.mean(0)),
                                    ("aligned", aligned),
                                    ("jitter", jitter),
                                    ("template", other[0]),
                                ]:
                                    pred = spikes(p)
                                    out = {}
                                    for tol in [0.5, 1, 2, 5]:
                                        start = hit = 0
                                        width = hz * tol / 1000
                                        for i in ref:
                                            while (
                                                start < len(pred)
                                                and pred[start] < i - width
                                            ):
                                                start += 1
                                            if (
                                                start < len(pred)
                                                and pred[start] <= i + width
                                            ):
                                                start += 1
                                                hit += 1
                                        out["f" + str(tol)] = (
                                            2 * hit / (len(pred) + len(ref))
                                        )
                                    result.append(
                                        dict(
                                            **info,
                                            sweep=r["order"][indices[j]],
                                            method=name,
                                            grid=grid,
                                            occ=int(len(pred) > 0),
                                            rmse=np.sqrt(np.mean((p - y) ** 2)),
                                            rel=np.std(p - y) / np.std(y),
                                            **out,
                                        )
                                    )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps([result, pool]))
                tmp.replace(dest)
            results, pools = json.load(open(dest))
            windows += results
            flow += pools
    write(P / "rate_scores.csv", windows)
    write(P / "rate_groups.csv", flow)


def summarize():
    import pandas as pd
    from base19 import ci

    g = pd.read_csv(P / "rate_scores.csv").assign(all="all")
    out = []
    for key in ["all", "kind"]:
        for (label, grid), a in g.groupby([key, "grid"]):
            vals = a.groupby(["method", "donor"]).mean(numeric_only=True)
            for m, z in a.groupby("method"):
                b = vals.loc[m]
                r = dict(label=label, grid=grid, method=m, n=len(z), donors=len(b))
                for k in ["occ", "rmse", "rel", "f0.5", "f1", "f2", "f5"]:
                    diff = b[k] - vals.loc["unaligned"][k]
                    lo, hi = ci(diff)
                    r.update(
                        {
                            k: b[k].mean(),
                            k + "_diff": diff.mean(),
                            k + "_lo": lo,
                            k + "_hi": hi,
                        }
                    )
                out.append(r)
    write(P / "rate_summary.csv", out)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        summarize()
