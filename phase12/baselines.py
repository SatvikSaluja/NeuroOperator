import sys

sys.path.insert(0, "phase11")
import human as h
from stats12 import *
from scipy.special import expit
from scipy.signal import lfilter

assert len(h.train) == 84 and len(h.val) == 22 and not h.train.keys() & h.val.keys()
vx, _, y, _ = h.stack(list(h.val.values()), 1)
x = np.vstack([z[0] for z in h.val.values()])
ids = np.repeat(np.arange(22), [len(z[0]) for z in h.val.values()])


def rest(y):
    return y[:, :16].mean(1, keepdims=True)


def spikes(y):
    return (y >= 0) & (np.c_[np.full(len(y), -65), y[:, :-1]] < 0)


def glm(tx, ty, seed):
    s = spikes(ty)

    def features(x):
        a = x - x[:, :16].mean(1, keepdims=True)
        return np.stack(
            [
                np.ones_like(x),
                a * 5,
                a**2 * 10,
                lfilter([0.05], [1, -0.95], a) * 5,
                np.broadcast_to(np.arange(128) / 128, x.shape),
            ],
            2,
        )

    def history(s):
        return np.stack([np.roll(s, k, 1) for k in range(1, 9)], 2).astype(float)

    hist = history(s)
    for k in range(8):
        hist[:, : k + 1, k] = 0
    f = np.concatenate([features(tx), hist], 2)
    w = np.zeros(f.shape[2])
    w[0] = -4
    for j in range(300):
        ix = np.random.default_rng([seed, j]).integers(len(tx), size=16)
        a = f[ix].reshape(-1, len(w))
        err = expit(a @ w) - s[ix].ravel()
        w -= 0.25 * (a.T @ err / len(a) + 0.001 * w)
    a = features(x) @ w[:5]
    events = np.zeros_like(x, bool)
    for t in range(128):
        n = min(t, 8)
        events[:, t] = a[:, t] + events[:, t - n : t][:, ::-1] @ w[5 : 5 + n] >= 0

    # Train-only passive component and spike-triggered residual template.
    def design(q):
        return np.stack(
            [
                lfilter([0.05], [1, -0.95], q - q[:, :16].mean(1, keepdims=True)),
                np.ones_like(q),
            ],
            2,
        )

    mask = ty < -30
    beta = np.linalg.lstsq(design(tx)[mask], (ty - rest(ty))[mask], rcond=None)[0]
    residual = ty - rest(ty) - design(tx) @ beta
    waves = [residual[i, t - 2 : t + 6] for i, t in zip(*np.where(s)) if 2 <= t <= 122]
    v = rest(y) + design(x) @ beta
    if waves:
        for i, t in zip(*np.where(events)):
            if 2 <= t <= 122:
                v[i, t - 2 : t + 6] += np.mean(waves, 0)
    return v, events


def lif(tx, ty, seed):
    rng = np.random.default_rng(seed)
    pars = np.array(
        [
            rng.uniform(a, b, 300)
            for a, b in [(3, 40), (20, 400), (8, 35), (0, 12), (10, 150), (-12, 0)]
        ]
    )

    def sim(q, r, p):
        tau, R, th, inc, decay, reset = p[:, :, None]
        v = np.zeros((len(tau), len(q)))
        a = v.copy()
        out = []
        for u in (q - q[:, :16].mean(1, keepdims=True)).T:
            v += (u * R - v - a) * 0.5 / tau
            fire = v >= th
            out.append(np.where(fire, 25, r[:, 0] + v))
            v = np.where(fire, reset, v)
            a = a * np.exp(-0.5 / decay) + inc * fire
        return np.stack(out, -1)

    best = min(
        (np.mean((v - ty) ** 2), i + j)
        for i in range(0, 300, 20)
        for j, v in enumerate(sim(tx, rest(ty), pars[:, i : i + 20]))
    )[1]
    return sim(x, rest(y), pars[:, best : best + 1])[0]


models = {}
details = []
for d, donors in enumerate(h.draws["16"]):
    rows = [h.train[k] for k in donors]
    tx, ty = [np.vstack([z[k] for z in rows]) for k in (0, 1)]
    for s in [11, 29, 67]:
        file = C / f"base-{d}-{s}.npz"
        if not file.exists():
            h.guard()
            v = dict(
                flat=np.broadcast_to(rest(y), y.shape),
                mean=rest(y) + np.mean([(z[1] - rest(z[1])).mean(0) for z in rows], 0),
            )
            v["glm"], ev = glm(tx, ty, s)
            v["alif"] = lif(tx, ty, s)
            v["proxy"] = np.load(h.C / f"human-proxy-16-{d}-{s}.npz")["v"]
            for arm in ["pretrained", "scratch"]:
                m = h.load("adapt", s, True)
                m.load_state_dict(
                    h.torch.load(
                        h.P / f"cache/models/eligible-{arm}-n16-d{d}-s{s}.pt",
                        weights_only=False,
                    )["model"]
                )
                with h.torch.no_grad():
                    v[arm] = (
                        h.forward(m, "adapt", (vx, None, None, None))[0].numpy() * 30
                        - 65
                    )
            with file.with_suffix(".tmp").open("wb") as out:
                np.savez_compressed(out, ev=ev, **v)
            file.with_suffix(".tmp").replace(file)
        with np.load(file) as z:
            for arm in z.files:
                if arm == "ev":
                    continue
                a = stats(z[arm], y, ids, z["ev"] if arm == "glm" else None)
                models.setdefault(arm, []).append(a)
                details.append(
                    dict(
                        draw=d, seed=s, model=arm, **dict(zip(keys, estimates([a])[0]))
                    )
                )
save("human_runs.csv", details)
pairs = [("proxy", k) for k in ["flat", "mean", "glm", "alif"]] + [
    ("pretrained", "scratch")
]
summarize("human", models, pairs)
ok = np.bincount(ids)[ids] > 1
mu = (
    rest(y)
    + np.stack(
        [
            (
                y[(ids == k) & (np.arange(len(ids)) != j)]
                - rest(y[(ids == k) & (np.arange(len(ids)) != j)])
            ).mean(0)
            for j, k in enumerate(ids)
            if ok[j]
        ]
    )
    if ok.all()
    else None
)
if mu is None:
    mu = np.array(
        [
            rest(y)[j] + (y - rest(y))[(ids == k) & (np.arange(len(ids)) != j)].mean(0)
            for j, k in enumerate(ids)
            if ok[j]
        ]
    )
sub = {"other_sweeps": [stats(mu, y[ok], ids[ok])], "proxy": []}
for f in sorted(C.glob("base-*.npz")):
    with np.load(f) as z:
        sub["proxy"].append(stats(z["proxy"][ok], y[ok], ids[ok]))
summarize("within", sub, [("proxy", "other_sweeps")])
print(len(y), ok.sum(), len(np.unique(ids[ok])))
