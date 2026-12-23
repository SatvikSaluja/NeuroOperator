import csv, sys, pathlib

sys.path.insert(0, "phase6")
from base import cfg, run as C, np, root as R, save
from fit import features, Net, torch
from scipy.optimize import linear_sum_assignment

P = pathlib.Path(__file__).parent
seeds = cfg["seeds"]


def write(name, rows):
    with (P / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def spikes(v):
    return (v >= 0) & (
        np.concatenate([np.full_like(v[..., :1], -65), v[..., :-1]], -1) < 0
    )


def match(a, b, tol):
    d = abs(a[:, None] - b[None, :])
    i, j = linear_sum_assignment(np.where(d <= tol, d, 1e6))
    ok = d[i, j] <= tol
    return i[ok], j[ok]


def metrics(a, y, start=0, events=None):
    a = a.reshape(-1, a.shape[-1])
    y = y.reshape(a.shape)
    assert np.isfinite(a).all() and np.isfinite(y).all()
    e = a - y
    rms = lambda v: np.sqrt(np.mean(v * v, -1))
    center = lambda v: v - v.mean(-1, keepdims=True)
    norm = rms(center(y))
    valid = norm > 1e-12
    raw_norm = rms(y)
    raw_valid = raw_norm > 0
    r = dict(
        mV=rms(e).mean(),
        relative=(rms(center(e))[valid] / norm[valid]).mean()
        if valid.any()
        else np.nan,
        constant=int(sum(~valid)),
        center_mV=rms(center(e)).mean(),
        raw_relative=(rms(e) / raw_norm).mean() if raw_valid.all() else np.nan,
    )
    s, t = (spikes(a) if events is None else events)[:, start:], spikes(y)[:, start:]
    n = s.sum() + t.sum()
    hits = np.zeros(3)
    lat = []
    for v, w in zip(s, t):
        i, j = map(np.flatnonzero, (v, w))
        if len(i) and len(j):
            hits += [len(match(i, j, k)[0]) for k in (1, 2, 4)]
            lat.append(abs(i[0] - j[0]) * 0.5)
    r.update(zip(["F05", "F1", "F2"], 2 * hits / n if n else [np.nan] * 3))
    r.update(
        countMAE=np.abs(s.sum(1) - t.sum(1)).mean(),
        obs=t.sum(),
        pred=s.sum(),
        both=len(lat),
        latMAE=np.mean(lat) if lat else np.nan,
    )
    return r


def mean(rows):
    return {
        k: np.nanmean([r[k] for r in rows])
        if any(np.isfinite(r[k]) for r in rows)
        else np.nan
        for k in rows[0]
    }


def learn(label, train, test, s, kind="tune"):
    torch.manual_seed(s)
    m = Net("gru", 24)
    if kind != "scratch":
        m.load_state_dict(
            torch.load(
                R / f"long-v2/models/0-{11 if label == 'real' else s}-9216.pt",
                weights_only=True,
            )["weights"]
        )
    if kind != "frozen":
        path = (
            C / f"{label}-{kind}-{s}-v2.pt"
            if label == "real"
            else C / f"{label}-{kind}-{s}.pt"
        )
        opt = torch.optim.Adam(m.parameters(), lr=0.002)
        x, p, y = train
        z = features(x, p)
        target = torch.tensor((y + 65) / 30, dtype=z.dtype)
        start = 0
        if path.exists():
            ck = torch.load(path, weights_only=True)
            m.load_state_dict(ck["net"])
            opt.load_state_dict(ck["opt"])
            start = ck["step"]
        for j in range(start, 300):
            b = np.random.default_rng([j, s]).integers(len(x), size=16)
            loss = ((m(z[b]) - target[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if (j + 1) % 50 == 0:
                save(
                    path,
                    lambda w: torch.save(
                        dict(net=m.state_dict(), opt=opt.state_dict(), step=j + 1), w
                    ),
                )
    with torch.no_grad():
        return m.eval()(features(*test[:2])).numpy() * 30 - 65
