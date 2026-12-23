from common import C, np, learn, seeds, spikes, write
from screen import result


def data(layer, split, n):
    d = [dict(np.load(C / f"{layer}-{split}-{i}.npz")) for i in range(n)]
    return (
        np.vstack([v["x"] for v in d]),
        np.repeat([v["p"] for v in d], 4, 0),
        np.vstack([v["y"] for v in d]),
    )


tr = data("L5", "train", 64)
te = data("L5", "test", 32)
ctrl = data("L2", "test", 32)
assert len(np.unique(np.vstack([tr[1], te[1]]), axis=0)) == 96
assert np.array_equal(ctrl[0], te[0])
rows = []
for arm in ("frozen", "tune"):
    a = np.stack([learn("layer", tr, te, s, arm) for s in seeds])
    np.savez_compressed(C / f"layer-{arm}.npz", a=a)
    y = te[2]
    fired = spikes(y).any(-1)
    burst = np.array([(np.diff(np.flatnonzero(v)) <= 20).any() for v in spikes(y)])
    rows.append(result(arm + "-L5", a, y))
    rows.append(result(arm + "-L2", a, ctrl[2]))
    for k, ix in [("silent", ~fired), ("burst", burst), ("other", fired & ~burst)] + [
        (name, np.arange(len(y)) % 4 == i)
        for i, name in enumerate(["step", "ramp", "noise", "synaptic"])
    ]:
        if ix.any():
            rows.append(result(arm + "-" + k, a[:, ix], y[ix]))
write("layer", rows)
