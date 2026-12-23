from common import C, np, seeds, learn, write, spikes
from screen import result, errors

d = [np.load(C / f"ca{i}.npz") for i in range(32, 64)]
x = np.vstack([v["x"] for v in d])
p = np.repeat([v["p"] for v in d], 4, 0)
y = np.concatenate([v["y"] for v in d], 1)
tr = [np.load(C / f"L5-train-{i}.npz") for i in range(64)]
train = (
    np.vstack([v["x"] for v in tr]),
    np.repeat([v["p"] for v in tr], 4, 0),
    np.vstack([v["y"] for v in tr]),
)
idx = np.random.default_rng(711).integers(32, size=(10000, 32))
rows = []
for arm in ["frozen", "tune"]:
    a = np.stack([learn("layer", train, (x, p), s, arm) for s in seeds])
    v, w = [errors(a, b).reshape(32, 4).mean(1) for b in y]
    lo, hi = np.percentile(1 - w[idx].mean(1) / v[idx].mean(1), [2.5, 97.5])
    for b, k in zip(y, ["intact", "off"]):
        bursts = sum((np.diff(np.flatnonzero(z)) <= 20).any() for z in spikes(b))
        rows.append(
            dict(
                **result(arm + "-" + k, a, b),
                bursts=bursts,
                off_reduction=1 - w.mean() / v.mean(),
                low=lo,
                high=hi,
            )
        )
write("calcium", rows)
