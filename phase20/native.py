import sys

sys.path.insert(0, "phase19")
from native19 import *

target = Path("phase20")
pred = np.load(C / "pred-replicate-multi.npz")
rows = []
for r in json.load(open(P / "replicate_manifest.json")):
    if not r["eligible"]:
        continue
    guard()
    with h5py.File(D / (r["subject"] + ".nwb")) as f:
        for k in r["order"][-2:]:
            u = f["stimulus/presentation/" + k]
            x = units(u, "amperes") * 1e12
            y = units(f["acquisition/" + k.replace("_DA", "_AD")], "volts") * 1000
            assert np.isclose(u["starting_time"].attrs["rate"], 50000)
            idx = np.flatnonzero(abs(np.diff(x)) > 0.1) + 1
            i = len(rows) // 15
            matches = [
                j - 376
                for j in idx
                if j >= 376
                and j + 2800 < len(y)
                and np.allclose(y[j - 376 : j + 2800 : 25], pred["y"][i])
            ]
            assert len(matches) == 1
            j = matches[0]
            y = y[j : j + 3176]
            v = np.interp(np.arange(len(y)) / 25, np.arange(128), pred["v"][i])
            a = spikes(y)
            residual = np.zeros_like(v)
            for t in a:
                s = slice(max(t - 75, 0), t + 151)
                residual[s] = y[s] - v[s]
            for ms in [0, 0.1, 0.25, 0.5, 1, 2, 5, 10]:
                for shift in [ms, -ms] if ms else [0]:
                    off = round(shift * 50)
                    grid = np.arange(len(y))
                    p = v + np.interp(grid - off, grid, residual, left=0, right=0)
                    b = spikes(p)
                    mse = np.mean((p - y) ** 2)
                    row = dict(
                        donor=r["subject"],
                        sweep=k,
                        ms=ms,
                        offset=off,
                        rmse=np.sqrt(mse),
                        rel=np.std(p - y) / np.std(y),
                        delta=mse - np.mean((v - y) ** 2),
                        peak=abs(y.max() - p.max()),
                        iae=0.02 * abs(y - p).sum(),
                        corr=np.corrcoef(y, p)[0, 1],
                        hit=int(bool(len(a) * len(b))),
                        labels=int(len(a) > 0) + int(len(b) > 0),
                    )
                    for tol in [0.5, 1, 2, 5]:
                        h = 0
                        l = 0
                        for t in a:
                            while l < len(b) and b[l] < t - tol * 50:
                                l += 1
                            if l < len(b) and abs(t - b[l]) <= tol * 50:
                                h += 1
                                l += 1
                        row["f" + str(tol)] = (
                            2 * h / (len(a) + len(b)) if len(a) + len(b) else np.nan
                        )
                    rows.append(row)
assert len(rows) == 510
write(target / "native.csv", rows)
