import json, pandas as pd
from sklearn.neural_network import MLPRegressor
from pilot import *


def data(folder):
    for r in json.load(open(folder + "/sources.json")):
        if not r.get("eligible"):
            continue
        z = np.load(folder + f"/cache/allen{r['cell']}.npz")
        a, y = z["a"], z["y"]
        rest = y[:, :15].mean(1)
        v = y - rest[:, None]
        candidates = []
        for t in (5, 10, 15, 20, 30, 50):
            h = a[:, None] * (1 - np.exp(-np.maximum(np.arange(128) - 15, 0) / (2 * t)))
            R = max(0, (h[:3] * v[:3]).sum() / (h[:3] ** 2).sum())
            candidates.append((((h * R - v)[:3] ** 2).sum(), t, R, h * R))
        _, t, R, b = min(candidates, key=lambda q: q[0])
        yield (
            r,
            a,
            y,
            rest,
            np.c_[a * 4, np.full(len(a), R / 100), np.full(len(a), t / 20)],
            b,
        )


train = list(data("phase15"))
test = list(data("phase16"))
assert len(test) == 63 and not {z[0]["donor"] for z in train} & {
    z[0]["donor"] for z in test
}
X = np.vstack([x[3:] for r, a, y, s, x, b in train])
Y = np.vstack([(y - s[:, None] - b)[3:] for r, a, y, s, x, b in train])
models = [
    MLPRegressor(
        hidden_layer_sizes=(32, 32), activation="tanh", max_iter=300, random_state=k
    ).fit(X, Y / 20)
    for k in [11, 29, 67]
]
old = pd.read_csv("phase16/mouse.csv").query("arm=='fixed'")
rows = []
for r, a, y, s, x, b in test:
    guard()
    v = np.mean([m.predict(x) * 20 for m in models], 0)
    q = np.clip(v, -20, 20)
    q[:, :16] = 0
    active = a[:3][y[:3].max(1) >= 0]
    for j in [-2, -1]:
        name = r["order"][j]
        common = dict(
            i=r["donor"],
            protocol=name,
            current=a[j],
            high=int(a[j] > 0.15),
            spike=int(y[j].max() >= 0),
            near=int(abs(a[j] - min(active)) <= 0.05) if len(active) else -1,
            R=x[j, 1] * 100,
            tau=x[j, 2] * 20,
        )
        for label, d in dict(
            rest=b * 0, fitted=b, residual=b + v, constrained=b + q
        ).items():
            rows.append(
                dict(
                    **common,
                    model=label,
                    **metrics(
                        y[j : j + 1] if j == -2 else y[-1:],
                        (s[j] + d[j])[None],
                        0.5,
                        True,
                    ),
                )
            )
        sub = old[(old.i == r["donor"]) & (old.protocol == name)]
        assert len(sub) == 4
        for _, row in sub.iterrows():
            rows.append(
                dict(
                    **common,
                    model=row.model,
                    **row[["rmse", "rel", "f1_1", "f1_0.5"]].to_dict(),
                )
            )
write(P / "mouse.csv", rows)
g = pd.DataFrame(rows)
out = []
for col in ["spike", "high", "near", "all"]:
    for k, z in g.groupby(col) if col != "all" else [(0, g)]:
        for m, t in z.groupby("model"):
            u = t.groupby("i")[["rmse", "rel", "f1_1", "f1_0.5"]].mean()
            out.append(
                dict(
                    group=col,
                    value=k,
                    model=m,
                    n=len(u),
                    undefined=t.f1_1.isna().sum(),
                    **u.mean().to_dict(),
                )
            )
write(P / "mouse_summary.csv", out)
