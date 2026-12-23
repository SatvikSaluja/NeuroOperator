"""One real-data anchor. All long-square NWB sweeps, no fitting to real data."""

import hashlib

from base import data, np, sys


def extract():
    import json

    import h5py

    records = json.loads((data / "allen.json").read_text())["msg"]
    s = [
        r
        for r in records
        if r["donor__species"] == "Homo Sapiens"
        and r["structure__layer"] in ["2", "3", "2/3"]
        and r["tag__dendrite_type"] == "spiny"
    ]
    cell = min(s, key=lambda r: r["specimen__id"])
    assert cell["specimen__id"] == 486940963 and cell["erwkf__id"] == 664222041
    rows = []
    with h5py.File(data / "allen.nwb") as f:
        for key, stim in f["stimulus/presentation"].items():
            if stim["aibs_stimulus_name"][()] != b"Long Square":
                continue
            resp = f["acquisition/timeseries"][key]
            rate = stim["starting_time"].attrs["rate"]
            assert rate == resp["starting_time"].attrs["rate"] == 200000
            # This NWB file already contains SI-valued arrays. Check against pA metadata.
            i = stim["data"][:].astype(float) * 1e12
            ticks = np.flatnonzero(abs(np.diff(i)) > 1) + 1
            assert len(ticks) == 4 and ticks[-1] - ticks[-2] == rate
            t = ticks[-2]
            amp = stim["aibs_stimulus_amplitude_pa"][()]
            assert abs(i[t] - i[t - 1] - amp) < 0.01
            ix = t - 1600 + np.arange(128) * 100
            v = resp["data"][:].astype(float)[ix + 99] * 1000
            assert -100 < v[:16].mean() < -40
            rows.append((int(key.split("_")[1]), amp, v))
    sweeps, amps, y = map(np.stack, zip(*rows))
    assert len(sweeps) == 23
    print(
        cell["structure__layer"],
        cell["structure__acronym"],
        len(sweeps),
        hashlib.sha256((data / "allen.nwb").read_bytes()).hexdigest(),
    )
    x = np.zeros((len(amps), 1, 3, 128))
    x[:, 0, 0, 16:] = amps[:, None] * 0.001
    np.savez(data / "windows.npz", sweeps=sweeps, amps=amps, y=y, x=x)


def simulate():
    import sim

    c = sim.Cell(0)
    with np.load(data / "windows.npz") as d:
        y = np.stack([sim.solve([c], x, np.ones((1, 4)))[0][0] for x in d["x"]])
    np.save(data / "template.npy", y)


def score():
    import torch
    from stress_model import get

    from evaluate import crossings, forecast, rmse, row, scores, write

    with np.load(data / "windows.npz") as d:
        y, x, amps, sweeps = d["y"], d["x"], d["amps"], d["sweeps"]
    preds = {"template": np.load(data / "template.npy")}
    with torch.no_grad():
        for s in [11, 29, 67]:
            preds[str(s)] = forecast(get("frozen", s)[0], x[:, 0], np.ones((len(x), 4)))

    def center(a):
        return a - a[:, :16].mean(1, keepdims=True)

    for name, v in preds.items():
        e = center(v) - center(y)
        row(
            "allen",
            arm=name,
            observed_rest=y[:, :16].mean(),
            predicted_rest=v[:, :16].mean(),
            baseline_corrected=np.sqrt(np.mean(e[:, 16:] ** 2, 1)).mean(),
            **scores(v, y),
        )
        for j in range(len(y)):
            row(
                "sweeps",
                arm=name,
                sweep=sweeps[j],
                pA=amps[j],
                observed=int(crossings(y[j]).sum()),
                predicted=int(crossings(v[j]).sum()),
                rmse=rmse(v[j], y[j]),
            )
    write()


if __name__ == "__main__":
    {"extract": extract, "sim": simulate, "score": score}[sys.argv[2]]()
