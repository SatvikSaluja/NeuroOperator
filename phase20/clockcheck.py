"""Verify stimulus order and restrict the timing audit to isolated interior crossings."""

import sys

sys.path.insert(0, "phase19")
from native19 import D, P, C, guard, json, units, spikes, np, h5py, write, Path

order = []
isolated = []
frozen = np.load(C / "pred-replicate-multi.npz")
i = 0
for r in json.load(open(P / "replicate_manifest.json")):
    if not r["eligible"]:
        continue
    guard()
    with h5py.File(D / (r["subject"] + ".nwb")) as f:
        for k in sorted(r["order"], key=lambda k: int(k.split("_")[1])):
            u = f["stimulus/presentation/" + k]
            order.append(
                dict(
                    subject=r["subject"],
                    sweep=k,
                    index=int(k.split("_")[1]),
                    start=float(np.asarray(u["starting_time"][()]).item()),
                )
            )
        for k in r["order"][-2:]:
            u = f["stimulus/presentation/" + k]
            x = units(u, "amperes") * 1e12
            y = units(f["acquisition/" + k.replace("_DA", "_AD")], "volts") * 1000
            changes = np.flatnonzero(abs(np.diff(x)) > 0.1) + 1
            onset = [
                j
                for j in changes
                if j >= 376
                and j + 2800 < len(y)
                and np.allclose(y[j - 376 : j + 2800 : 25], frozen["y"][i])
            ]
            assert len(onset) == 1
            j = onset[0]
            y = y[j - 376 : j + 2800]
            v = np.interp(np.arange(len(y)) / 25, np.arange(128), frozen["v"][i])
            i += 1
            a = spikes(y)
            if len(a) != 1 or min(a[0], len(y) - 1 - a[0]) < 200:
                continue
            t = a[0]
            for shift in [-50, 50]:
                p = v.copy()
                p[t - 75 + shift : t + 151 + shift] += (y - v)[t - 75 : t + 151]
                b = spikes(p)
                isolated.append(
                    dict(
                        donor=r["subject"],
                        sweep=k,
                        shift=shift / 50,
                        delta=((p - y) ** 2 - (v - y) ** 2).mean(),
                        rmse=np.sqrt(np.mean((p - y) ** 2)),
                        rel=np.std(p - y) / np.std(y),
                        **{
                            "f" + str(tol): 2
                            * int(np.any(abs(b - t) <= 50 * tol))
                            / (1 + len(b))
                            for tol in [0.5, 1, 2, 5]
                        },
                    )
                )
assert i == 34
write(Path("phase20/clock.csv"), order)
write(Path("phase20/interior.csv"), isolated)
