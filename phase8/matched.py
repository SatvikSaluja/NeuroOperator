from cell import dataset, fit, load, forward
from shared import check, ci, err, np, score, seeds, stack, torch, write, sys

train = dataset()
te = dataset("L5", "test")
y = np.vstack(stack("L5test", 24)["y"])
which = sys.argv[2]
arms = (
    ["reset", "reset_scratch", "adapt", "short"]
    if which == "context"
    else ["joint", "latency", "adapt"]
)
preds = {}
rows = []
pairs = []
for arm in arms:
    preds[arm] = []
    for s in seeds:
        check()
        if arm in ("reset", "reset_scratch", "joint"):
            fit(arm, s, train)
        with torch.no_grad():
            v = forward(load(arm, s).eval(), arm, te)[0].numpy() * 30 - 65
        preds[arm].append(v)
        rows.append(dict(arm=arm, seed=s, **score(v, y)))
for arm, base in (
    [("adapt", "reset"), ("short", "reset_scratch")]
    if which == "context"
    else [("joint", "latency"), ("joint", "adapt")]
):
    for k in ("mV", "relative"):

        def per(a):
            if k == "mV":
                return err(a, y)
            delta = a - y
            return np.linalg.norm(
                delta - delta.mean(-1, keepdims=True), axis=-1
            ) / np.linalg.norm(y - y.mean(-1, keepdims=True), axis=-1)

        v, b = [
            per(np.stack(preds[key])).reshape(3, 24, 4).mean((0, 2))
            for key in (arm, base)
        ]
        d, l, h = ci(v - b)
        pairs.append(
            dict(
                arm=arm,
                control=base,
                metric=k,
                estimate=v.mean(),
                reference=b.mean(),
                delta=d,
                low=l,
                high=h,
            )
        )
write(which, rows)
write(which + "_pairs", pairs)
