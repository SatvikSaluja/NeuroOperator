import json, h5py, collections
from common import P, C, np, write, save

rows = []
for r in json.loads((P / "sources.json").read_text())["cases"]:
    if r.get("failed"):
        continue
    with h5py.File(C / f"{r['id']}.nwb") as f:
        types = collections.Counter()
        data = []
        for key, u in f["stimulus/presentation"].items():
            tag = u["aibs_stimulus_name"][()].decode()
            types[tag] += 1
            if tag != "Long Square":
                continue
            v = f["acquisition/timeseries"][key]
            rate = int(u["starting_time"].attrs["rate"])
            assert rate == v["starting_time"].attrs["rate"] and rate % 2000 == 0
            i = u["data"][:].astype(float) * 1e12
            amp = float(u["aibs_stimulus_amplitude_pa"][()])
            if abs(amp) < 0.01:
                continue
            starts = np.flatnonzero(np.isclose(np.diff(i), amp, atol=0.01)) + 1
            candidates = [
                t
                for t in starts
                if np.ptp(i[t : t + rate]) < 0.01
                if t + rate < len(i) and abs(i[t + rate] - i[t] + amp) < 0.01
            ]
            assert len(candidates) == 1, (r["id"], key, candidates)
            t = candidates[0]
            step = rate // 2000
            y = (
                v["data"][t - 16 * step : t + 112 * step].astype(float)[
                    step - 1 :: step
                ]
                * 1000
            )
            assert len(y) == 128 and np.isfinite(y).all() and np.max(abs(y)) < 250
            data.append((amp, y, key))
        assert len(data) == types["Long Square"]
        rows.append(
            dict(
                cell=r["id"],
                split=r["split"],
                version=f["nwb_version"][()].decode(),
                long=types["Long Square"],
                used=len(data),
                noise=types["Noise 1"] + types["Noise 2"],
            )
        )
        if data:
            amp, y, key = map(np.array, zip(*data))
            save(C / f"{r['id']}.npz", lambda w: np.savez(w, amp=amp, y=y, key=key))
write("cells", rows)
