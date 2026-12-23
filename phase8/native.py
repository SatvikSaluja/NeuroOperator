from shared import *
import h5py

rows = []
for r in csv.DictReader(open("phase7/cells.csv")):
    if r["split"] != "test":
        continue
    cell = r["cell"]
    d = np.load(f"phase7/cache/{cell}.npz")
    with h5py.File(f"phase7/cache/{cell}.nwb") as f:
        for k, y in zip(d["key"], d["y"]):
            u = f["stimulus/presentation"][k]
            t = (
                np.flatnonzero(abs(np.diff(u["data"][:].astype(float) * 1e12)) > 0.01)[
                    -2
                ]
                + 1
            )
            rate = int(u["starting_time"].attrs["rate"])
            a = f["acquisition/timeseries"][k]["data"][t - 1 : t + rate]
            events = spikes(a)[1:]
            rows.append(
                dict(
                    cell=cell,
                    sweep=k,
                    rate=rate,
                    sampled=spikes(y)[16:].sum(),
                    native=events[: int(0.056 * rate)].sum(),
                    full=events.sum(),
                )
            )
write("native", rows)
