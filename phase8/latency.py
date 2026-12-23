from cell import *

tr = dataset()
te = dataset("L5", "test")
y = np.vstack(stack("L5test", 24)["y"])
rows = []
p = {}
for arm in ["latency", "adapt"]:
    preds = []
    for s in seeds:
        if arm == "latency":
            fit(arm, s, tr)
        with torch.no_grad():
            a = forward(load(arm, s), arm, te)[0].numpy() * 30 - 65
        preds.append(a)
        r = metrics(a, y)
        rows.append(
            dict(
                arm=arm,
                seed=s,
                **score(a, y),
                matched_traces=r["both"],
                conditional_latency=r["latMAE"],
            )
        )
    p[arm] = np.stack(preds)
write("latency", rows)
v = summary(
    "latency",
    p["latency"].reshape(3, 24, 4, 128),
    y.reshape(24, 4, 128),
    p["adapt"].reshape(3, 24, 4, 128),
)
write("latency_pair", [v])
