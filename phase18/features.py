from scoring import *
import efel

assert efel.__version__ == "5.7.34"
names = [
    "Spikecount",
    "AP_duration_half_width",
    "time_to_first_spike",
    "AP_amplitude",
    "adaptation_index",
    "peak_time",
    "AHP_depth",
    "ISI_values",
]


def extract(y):
    t = np.arange(len(y)) * 0.5
    vals = efel.get_feature_values(
        [dict(T=t, V=y.astype(float), stim_start=[7.5], stim_end=[t[-1]])],
        names,
        raise_warnings=False,
    )[0]
    out = {
        k: float(np.mean(vals[k])) if vals[k] is not None and len(vals[k]) else np.nan
        for k in names
    }
    idx = spikes(y)
    out["independent"] = len(idx)
    out["early_late"] = np.max(y[16:56]) - np.mean(y[-30:]) if not len(idx) else np.nan
    out["amplitude"] = y[16:].max() - y[:15].mean()
    return out


def run(family):
    rows = []
    for r, z in cells("fresh" if family == "check" else "phase16"):
        d = r["donor"]
        dest = C / f"{family}-feature{d}.csv"
        if not dest.exists():
            a, y = z["a"], z["y"]
            out = []
            with np.load(C / f"{family}{d}.npz") as f:
                for h in (128, 2016):
                    arms = {"recorded": y[-2:, :h]}
                    arms.update(
                        {
                            k.rsplit("_", 1)[0]: f[k][:, :h]
                            for k in f.files
                            if k.endswith("_" + str(h))
                        }
                    )
                    if len(arms) == 1:
                        continue
                    for model, traces in arms.items():
                        active = [a[j] for j in [-2, -1] if len(spikes(traces[j]))]
                        for j in [-2, -1]:
                            out.append(
                                dict(
                                    donor=d,
                                    sweep=r["order"][j],
                                    model=model,
                                    h=h // 2,
                                    rheobase=min(active) if active else np.nan,
                                    **extract(traces[j]),
                                )
                            )
            write(dest, out)
        with dest.open() as g:
            rows.extend(list(csv.DictReader(g)))
    write(P / f"{family}_features.csv", rows)
    g = pd.read_csv(P / f"{family}_features.csv")
    key = ["donor", "sweep", "h"]
    ref = g[g.model == "recorded"].drop(columns="model")
    result = []
    for (m, h), b in g.groupby(["model", "h"]):
        q = b.merge(ref, on=key, suffixes=("", "_true"), validate="1:1")
        for k in names + ["rheobase", "amplitude", "early_late", "independent"]:
            v = q[k] - q[k + "_true"]
            result.append(
                dict(
                    model=m,
                    h=h,
                    feature=k,
                    defined=int(v.count()),
                    missing_ref=q[k + "_true"].isna().sum(),
                    missing_model=q[k].isna().sum(),
                    donors=q.loc[v.notna(), "donor"].nunique(),
                    mae=v.abs().groupby(q.donor).mean().mean(),
                )
            )
    write(P / f"{family}_feature_errors.csv", result)


if __name__ == "__main__":
    run(sys.argv[1])
