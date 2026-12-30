from report import *

files = sorted(C.glob("traj-*.csv"))
assert len(files) == 88
g = pd.concat([pd.read_csv(f) for f in files])
assert g.total.max() <= 1024 and (g.calls <= g.total).all()
g.to_csv(P / "trajectory.csv", index=False)
rows = []
for (i, noise, method), z in g.groupby(["i", "noise", "method"]):
    for cap in [8, 16, 32, 64, 128, 256, 512, 1024]:
        affordable = z[z.calls <= cap]
        if affordable.empty:
            continue
        row = affordable.iloc[affordable.loss.argmin()].to_dict()
        rows.append(dict(cap=cap, **row))
write(P / "checkpoints.csv", rows)
