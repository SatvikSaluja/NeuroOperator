import sys

sys.path.insert(0, "phase19")
from human import readlib
from test19 import *

out = Path("phase20")


def audit():
    rows = []
    for s in ["cal", "evaluation", "replicate", "external"]:
        g = pd.read_csv(P / f"{s}_scores.csv")
        h = g.pivot(
            index=["donor", "sweep", "model"], columns="mode", values="rmse"
        ).dropna(subset=["hybrid"])
        for k, tbl in h.groupby(level="model"):
            d = tbl.hybrid - tbl.voltage
            rows.append(
                dict(
                    scope=s,
                    model=k,
                    n=len(d),
                    worse=(d > 0).sum(),
                    equal=(d == 0).sum(),
                    better=(d < 0).sum(),
                )
            )
    write(out / "audit.csv", rows)


def render(y, v, events, default):
    a = spikes(y)
    if not len(a):
        return default
    r = v.copy()
    for j in events:
        i = a[np.argmin(abs(a - j))]
        for u in range(-3, 7):
            if 0 <= i + u < 128 and 0 <= j + u < 128:
                r[j + u] = v[j + u] + y[i + u] - v[i + u]
    return r


def scores(y, p):
    a, b = spikes(y), spikes(p)
    m = measure(y, p)
    m.update(
        mse=np.mean((p - y) ** 2),
        peak=abs(y.max() - p.max()),
        corr=np.corrcoef(y, p)[0, 1],
        iae=0.5 * abs(y - p).sum(),
        positive=int(len(b) > 0),
        actual=int(len(a) > 0),
        hit=int(bool(len(a) * len(b))),
    )
    if len(a) * len(b):
        d = abs(a[:, None] - b[None, :])
        m["distance"] = 0.25 * (d.min(0).mean() + d.min(1).mean())
        pairs = []
        j = 0
        for i in a:
            while j < len(b) and b[j] < i - 4:
                j += 1
            if j < len(b) and abs(i - b[j]) <= 4:
                pairs.extend(
                    [
                        (y[i + u] - p[b[j] + u]) ** 2
                        for u in range(-2, 3)
                        if 0 <= i + u < 128 and 0 <= b[j] + u < 128
                    ]
                )
                j += 1
        if pairs:
            m["aligned"] = np.sqrt(np.mean(pairs))
    return m


def run(s):
    lib = split()["evaluation"] if s == "evaluation" else readlib(s)
    f = np.load(C / f"pred-{s}-multi.npz")
    ad = controls(lib)[2]
    oldscores = pd.read_csv(P / f"{s}_scores.csv")
    check = oldscores.query("mode=='hybrid' and model=='multi-96-96-24-300-0'")
    rows = []
    for i, meta in enumerate(ids(lib)):
        guard()
        z = lib[i // 2][1]
        y = f["y"][i]
        v = f["v"][i]
        assert np.allclose(y, z["y"][i % 2 - 2, :128])
        ev = decode(*[f[k][i] for k in ["prob", "cnt", "density"]])

        def insert(e):
            return hybrid(v, e, z["a"][i % 2 - 2], z["a"][:3], z["y"][:3, :128], ad[i])

        a = spikes(y)
        p = insert(ev)
        np.testing.assert_allclose(measure(y, p)["rmse"], check.iloc[i].rmse, atol=1e-5)
        r = render(y, v, a, v) - v

        def add(name, p, shift=0):
            rows.append(dict(**meta, method=name, shift=shift, **scores(y, p)))

        add("voltage", v)
        add("hybrid", p)
        add("timing", insert(a))
        add("shape", render(y, v, ev, p))
        for ms in [0, 0.1, 0.25, 0.5, 1, 2, 5, 10]:
            for delta in [ms, -ms] if ms else [0]:
                x = np.arange(128)
                add(
                    f"both_{ms}",
                    v + np.interp(x - 2 * delta, x, r, left=0, right=0),
                    delta,
                )
    write(out / f"{s}.csv", rows)
    result = []
    g = pd.DataFrame(rows)
    for sub, u in [("all", g), ("active", g[g.actual == 1])]:
        base = u[u.method == "voltage"].groupby("donor").mse.mean()
        for k, h in u.groupby("method", sort=False):
            w = h.groupby("donor").mean(numeric_only=True)
            d = w.mse - base
            lo, hi = ci(d)
            result.append(
                dict(
                    scope=s,
                    subset=sub,
                    method=k,
                    donors=len(w),
                    n=h.sweep.size // h["shift"].nunique(),
                    delta=d.mean(),
                    lo=lo,
                    hi=hi,
                    occ=division(2 * w.hit.mean(), w.actual.mean() + w.positive.mean()),
                    **w.drop(columns=["shift"]).mean().to_dict(),
                )
            )
    return result


if __name__ == "__main__":
    audit()
    write(out / "oracle.csv", run("evaluation") + run("replicate"))
