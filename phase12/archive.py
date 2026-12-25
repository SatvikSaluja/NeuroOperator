from stats12 import *

root = Path("phase6/wiring-v1")
rows = []
for name in ["ring", "sparse"]:
    y = np.vstack([np.load(root / f"data/pair-{i:04}.npz")[name] for i in range(128)])
    for s in (11, 29, 67):
        v = np.load(root / f"models/9216-{s}-{name}.npz")["pred"].reshape(-1, 128)
        a = stats(v, y, np.arange(len(v)) // 16)
        rows.append(dict(graph=name, seed=s, **dict(zip(keys, estimates([a])[0]))))
save("historical.csv", rows)
