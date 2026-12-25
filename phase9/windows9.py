"""Recorded stimuli, onset windows and native-rate counts. No weights loaded."""

import csv, json, h5py, numpy as np
from fetch9 import guard, P, C, sha


def write(name, rows):
    path = P / (name + ".csv")
    with path.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def window(u, v, tag, dandi):
    rate = int(u["starting_time"].attrs["rate"])
    require(rate == v["starting_time"].attrs["rate"], "different rates")
    a, b = (np.asarray(z["starting_time"][()]).item() for z in (u, v))
    require(
        (dandi and np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-8,
        "unmatched sweep clocks",
    )
    i = u["data"][:].astype(float) * (1 if dandi else 1e12)
    y = v["data"][:].astype(float) * (1 if dandi else 1000)
    amp = count = np.nan
    if dandi:
        edges = np.flatnonzero(abs(np.diff(i)) > 1) + 1
        require(len(edges) == 2, "not two edges")
        t, b = edges
        amp = i[t] - i[t - 1]
        require(
            b - t >= rate // 2
            and abs(i[b] - i[b - 1] + amp) < 1
            and np.ptp(i[t:b]) <= 1,
            "nonrectangular",
        )
    elif tag == "Long Square":
        amp = float(u["aibs_stimulus_amplitude_pa"][()])
        require(abs(amp) > 0.01, "zero step")
        starts = np.flatnonzero(np.isclose(np.diff(i), amp, atol=0.01)) + 1
        hits = [
            j
            for j in starts
            if j + rate < len(i)
            and np.ptp(i[j : j + rate]) < 0.01
            and abs(i[j + rate] - i[j] + amp) < 0.01
        ]
        require(len(hits) == 1, "ambiguous step")
        t = hits[0]
    else:
        active = np.flatnonzero(abs(i[rate // 2 :]) > 1)
        require(len(active), "no drive")
        t = rate // 2 + active[0]
    bins = t + np.rint(np.arange(-15, 113) * rate / 2000).astype(int) - 1
    require(bins[0] >= 0 and bins[-1] < min(len(i), len(y)), "incomplete")
    if tag == "Long Square":
        require(t + rate // 2 <= len(y), "short voltage")
        v0 = y[t - 1 : t + rate // 2]
        require(np.isfinite(v0).all(), "nonfinite step")
        count = int(((v0[1:] >= 0) & (v0[:-1] < 0)).sum())
    x = i[bins] / 1000
    z = y[bins]
    require(np.isfinite(x + z).all(), "nonfinite")
    return x, z, amp, count, rate, t


if __name__ == "__main__":
    rows = []
    cells = []
    for r in json.load(open(P / "sources.json")) + json.load(
        open(P / "temperature.json")
    ):
        guard()
        if "error" in r:
            continue
        key = r["cell"]
        d = r["group"].startswith("DANDI")
        path = C / (key + ".nwb")
        assert sha(path) == r["sha256"]
        data = []
        with h5py.File(path) as f:
            version = (
                str(f.attrs["nwb_version"]) if d else f["nwb_version"][()].decode()
            )
            vs = (
                {int(v.attrs["sweep_number"]): v for v in f["acquisition"].values()}
                if d
                else f["acquisition/timeseries"]
            )
            if d:
                require(
                    len(vs) == len(f["acquisition"]), "duplicate voltage sweep numbers"
                )
                subject = f["general/subject/subject_id"].asstr()[()]
                require(
                    subject.replace("_", "-") == r["donor"].removeprefix("sub-"),
                    "unexpected subject",
                )
            seen = set()
            for k, u in f["stimulus/presentation"].items():
                tag = "Long Square" if d else u["aibs_stimulus_name"][()].decode()
                idx = int(u.attrs["sweep_number"]) if d else k
                require(idx not in seen, "duplicate stimulus index")
                seen.add(idx)
                row = dict(
                    cell=key,
                    protocol=tag,
                    sweep=k,
                    index=idx,
                    status="ok",
                    rate="",
                    onset="",
                    amplitude="",
                    count="",
                )
                rows.append(row)
                try:
                    require(
                        tag in ["Long Square", "Ramp", "Noise 1", "Noise 2"],
                        "outside protocol",
                    )
                    require(idx in vs, "no response")
                    x, y, amp, count, rate, t = window(u, vs[idx], tag, d)
                except ValueError as e:
                    row.update(status=str(e))
                    continue
                row.update(rate=rate, onset=t, amplitude=amp, count=count)
                data.append([x, y, tag, amp, count, k])
            cells.append(
                dict(
                    group=r["group"],
                    donor=r["donor"],
                    cell=key,
                    version=version,
                    used=len(data),
                    unmatched_voltage=len(set(vs) - seen) if d else "",
                )
            )
        if data:
            out = C / (key + ".npz")
            with out.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(
                    stream,
                    **dict(
                        zip(
                            ["x", "y", "tag", "amp", "count", "sweep"],
                            map(np.array, zip(*data)),
                        )
                    ),
                )
            out.with_suffix(".tmp").replace(out)
    write("cells", cells)
    write("sweeps", rows)
