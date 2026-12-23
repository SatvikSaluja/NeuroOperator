from common import C, np
import h5py


def noise_data(rows):
    ids = []
    keys = []
    drive = []
    y = []
    for r in rows:
        if r["split"] != "test":
            continue
        with h5py.File(C / (r["cell"] + ".nwb")) as f:
            for key, u in f["stimulus/presentation"].items():
                tag = u["aibs_stimulus_name"][()].decode()
                if tag not in ["Noise 1", "Noise 2"]:
                    continue
                rate = int(u["starting_time"].attrs["rate"])
                v = f["acquisition/timeseries"][key]
                assert rate % 2000 == 0 and rate == v["starting_time"].attrs["rate"]
                step = rate // 2000
                i = u["data"][rate:].astype(float) * 1e9
                t = np.flatnonzero(abs(i) > 0.0001)[0]
                x = i[t - step * 16 : t + step * 112].reshape(128, step).mean(1)
                assert np.max(abs(x[:16])) < 0.0001 and np.max(abs(x)) < 10
                t += rate
                a = (
                    v["data"][t - step * 16 : t + step * 112].astype(float)[
                        step - 1 :: step
                    ]
                    * 1000
                )
                ids.append(r["cell"])
                keys.append(tag + " " + key)
                drive.append(x)
                y.append(a)
    assert len(y) == sum(int(r["noise"]) for r in rows if r["split"] == "test")
    x = np.zeros((len(ids), 3, 128))
    x[:, 0] = drive
    return (x, np.ones((len(ids), 4)), np.stack(y)), np.array(ids), keys
