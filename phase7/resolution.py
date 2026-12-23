from common import R, np, seeds, torch, write, csv
from screen import spread, screen, cutoff
from grid_fit import collect, build, encode, key


def pred(d, arm):
    x, b = encode(d, arm)
    out = []
    for s in seeds:
        m = build()
        m.load_state_dict(torch.load(key(arm, s), weights_only=True)["state"])
        with torch.no_grad():
            out.append((d["q"] + (m.eval()(x) * b).numpy()).sum(1))
    return np.stack(out)


def score(a, y):
    y = y.sum(1)
    e = a - y
    rms = lambda z: np.sqrt((z * z).mean(-1))
    center = lambda z: z - z.mean(-1, keepdims=True)
    return (
        rms(e).mean(),
        (rms(e) / rms(y)).mean(),
        (rms(center(e)) / rms(center(y))).mean(0),
    )


d = collect(range(96, 120), [40, 160])
a = pred(d, "clock")
c = cutoff(spread(a), score(a, d["y"])[2] > 0.05)
prior = {
    (int(r["grid"]), r["model"]): float(r["mean"])
    for r in csv.DictReader(open(R / "grid-v1/summary.csv"))
}
rows = []
risk = []
for n in [40, 80, 160, 320]:
    d = collect(range(120, 184), [n])
    for arm in ["Q2", "F20Scaled", "blind", "clock", "scaled"]:
        a = (
            d[{"Q2": "q", "F20Scaled": "f"}[arm]].sum(1)[None]
            if arm in ["Q2", "F20Scaled"]
            else pred(d, arm)
        )
        rm, raw, rel = score(a, d["y"])
        np.testing.assert_allclose(raw, prior[n, arm], rtol=1e-5)
        rows.append(
            dict(grid=n, arm=arm, RMSE=rm, raw_relative=raw, relative=rel.mean())
        )
        if arm == "clock":
            risk.append(dict(grid=n, **screen(spread(a), rel > 0.05, c)))
write("grid", rows)
write("grid-risk", risk)
