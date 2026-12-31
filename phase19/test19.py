from learn import *
from scipy.special import ndtr, gammaln
from sklearn.metrics import roc_auc_score, average_precision_score
from neural import Net
from events import Joint
from active import active
from overlay import overlay
from passive import rc
from functools import lru_cache


def ids(lib):
    return [
        dict(donor=r["donor"], sweep=r["order"][j], kind=r["kind"])
        for r, z in lib
        for j in [-2, -1]
    ]


def inputs(lib):
    X = []
    Y = []
    B = []
    for r, z in lib:
        for j in [-2, -1]:
            x, y, b = example(z, [0, 1, 2], j)
            X.append(x)
            Y.append(z["y"][j, :128])
            B.append(b)
    return t.Tensor(np.stack(X)), np.stack(Y), np.array(B)[:, None]


def controls(lib):
    out = []
    for r, z in lib:
        a, y = z["a"], z["y"]
        rest = y[-2:, :15].mean(1)
        f = old / f"check{r['donor']}.npz"
        if r["group"] != "external" and f.exists():
            with np.load(f) as q:
                out.append(np.stack([q["fitted_128"], q["gated_128"], q["adex_128"]]))
        else:
            x, _, b = inputs([(r, z)])
            p = []
            for seed in [181, 182, 183]:
                net = Net("gated")
                net.load_state_dict(
                    t.load(
                        Path("phase18/weights") / f"gated-{seed}.pt", weights_only=True
                    )["net"]
                )
                p.append(net(x).detach().numpy() * 20 + b)
            g = rc(a[:3], y[:3], 128, 128)[0]
            out.append(
                np.stack(
                    [
                        a[-2:, None] * g + b,
                        np.mean(p, 0),
                        active(
                            a[:3],
                            y[:3],
                            a[-2:],
                            rest[:, 0] if rest.ndim > 1 else rest,
                            128,
                        )[0]["adex_128"],
                    ]
                )
            )
    return np.concatenate(out, axis=1)


def decode(p, mu, times):
    indices = []
    mass = times.copy()
    mass[:16] = -np.inf
    if p >= 0.5:
        for _ in range(max(1, round(float(mu)))):
            k = mass.argmax()
            if not np.isfinite(mass[k]):
                break
            indices.append(k)
            mass[max(0, k - 3) : k + 4] = -np.inf
    return np.sort(indices)


def hybrid(v, events, q, a, y, adex):
    pred = v.copy()
    choices = [
        (abs(amp - q), j, spikes(w)[0])
        for j, (amp, w) in enumerate(zip(a, y))
        if len(spikes(w))
    ]
    if choices:
        _, i, k = min(choices)
        source = y[i]
    elif len(spikes(adex)):
        source = adex
        k = spikes(adex)[0]
    else:
        source = np.array([-65, -60, -38, 30, -20, -60, -65])
        k = 3
    for j in events:
        for h in range(-3, 4):
            if 0 <= j + h < 128 and 0 <= k + h < 128:
                u = abs(h) / 3
                pred[j + h] = u * pred[j + h] + (1 - u) * source[k + h]
    return pred


def loadnet(job, s):
    f = t.load(C / f"{label(job)}-{s}.pt", weights_only=True)
    net = Model(job[3])
    net.load_state_dict(f["net"])
    return net.eval()


def absnorm(x, s):
    u = x / s
    return x * (2 * ndtr(u) - 1) + s * np.sqrt(2 / np.pi) * np.exp(-0.5 * u * u)


def mixtures(y, mu, sd, w):
    log = np.zeros_like(y)
    crps = log.copy()
    for i in range(len(mu)):
        log += (
            w[i]
            * np.exp(-0.5 * ((y - mu[i]) / sd[i]) ** 2)
            / sd[i]
            / np.sqrt(2 * np.pi)
        )
        crps += w[i] * absnorm(y - mu[i], sd[i])
        for j in range(len(mu)):
            crps -= 0.5 * w[i] * w[j] * absnorm(mu[i] - mu[j], np.hypot(sd[i], sd[j]))
    return -np.log(np.maximum(log, 1e-300)).mean(1), crps.mean(1)


def qidx(p, q):
    return min(127, np.searchsorted(p.cumsum(), q))


def measure(y, p, event_times=None):
    a = spikes(y)
    b = spikes(p) if event_times is None else event_times
    mask = np.ones(len(y), bool)
    for i in a:
        mask[max(0, i - 4) : i + 11] = False
    e = p - y
    out = dict(
        rmse=np.sqrt(np.mean(e**2)),
        rel=np.std(e) / max(1e-10, y.std()),
        sub=np.sqrt(np.mean(e[mask] ** 2)) if mask.any() else np.nan,
        count=len(a),
        pred=len(b),
        count_mae=abs(len(a) - len(b)),
        latency=abs(a[0] - b[0]) / 2 if len(a) * len(b) else np.nan,
    )
    for tol in [0.5, 1, 2, 5]:
        out["f" + str(tol)] = division(2 * match(a, b, 2 * tol), len(a) + len(b))
    return out


@t.no_grad()
def predict(job, x, b):
    model = job[0]
    ps = []
    eventdata = []
    mus = []
    scales = []
    weights = []
    intervals = []
    for seed in SEEDS:
        v, o = loadnet(job, seed)(x)
        ev = event(v, o, model)
        eventdata.append(
            [q.numpy() for q in [ev[0].sigmoid(), ev[1], ev[2].exp(), ev[3].exp()]]
        )
        m, s, r, u, w = [a.numpy() for a in distribution(v, o, model)]
        mus.extend([m * 20 + b, r * 20 + b])
        scales.extend([20 * s, 20 * u])
        weights.extend([(1 - w) / 3, w / 3])
        ps.append((m * (1 - w) + r * w) * 20 + b)
        if model == "quantile":
            intervals.append(
                [
                    (v - F.softplus(o[:, :, 2])).numpy() * 20 + b,
                    (v + F.softplus(o[:, :, 3])).numpy() * 20 + b,
                ]
            )
    info = [np.mean(k, axis=0) for k in zip(*eventdata)]
    return (
        np.stack(ps),
        info,
        np.stack(mus),
        np.stack(scales),
        np.stack(weights),
        np.mean(intervals, axis=0) if intervals else None,
    )


@t.no_grad()
def evaluate(lib, scope):
    x, y, b = inputs(lib)
    meta = ids(lib)
    baseline, gated, adex = controls(lib)
    rows = []

    def add(i, m, p, mode="voltage", events=None, **kwargs):
        row = dict(**meta[i], model=m, mode=mode, **measure(y[i], p, events), **kwargs)
        rows.append(row)

    for i, (r, z) in enumerate(lib):
        for j in range(2):
            k = 2 * i + j
            for m, v in [
                ("fitted", baseline[k]),
                ("gated", gated[k]),
                ("adex", adex[k]),
                *overlay(
                    z["a"][:3], z["y"][:3, :128], z["a"][j - 2], gated[k], adex[k]
                ),
            ]:
                add(k, m, v)
    orig = []
    for seed in [181, 182, 183]:
        net = Joint()
        net.load_state_dict(
            t.load(Path("phase18/weights") / f"events{seed}.pt", weights_only=True)
        )
        v, l, o = net(x)
        orig.append([v.numpy() * 20 + b, l.exp().numpy(), o.sigmoid().numpy()])
    V, L, O = [np.mean(a, axis=0) for a in zip(*orig)]
    for i in range(len(y)):
        add(i, "joint18", V[i])
        add(i, "joint18", V[i], "events", decode(O[i], L[i].sum(), L[i]), prob=O[i])
    for job in JOBS if scope in ["cal", "evaluation"] else [JOBS[5]]:
        guard()
        name = label(job)
        arm = job[0]
        is_event = arm in ["multi", "gauss", "mixture", "process", "survival"]
        ps, (prob, cnt, density, first), mu, sd, w, Q = predict(job, x, b)
        V = ps.mean(0)
        spread = np.std(ps, axis=0)
        sigma = np.sqrt(np.maximum(1e-6, (w * (mu**2 + sd**2)).sum(0) - V**2))
        if arm in ["gauss", "mixture"]:
            nll, crps = mixtures(y, mu, sd, w)
        if job in [JOBS[0], JOBS[5], JOBS[6], JOBS[7]]:
            save(
                C / f"pred-{scope}-{arm}.npz",
                y=y,
                v=V,
                sigma=sigma,
                spread=spread,
                prob=prob,
                cnt=cnt,
                first=first,
                density=density,
                baseline=baseline,
                rest=b,
            )
        for i in range(len(y)):
            args = dict(spread=spread[i].mean())
            if arm in ["gauss", "mixture"]:
                args.update(voltage_nll=nll[i], crps=crps[i])
            if Q is not None:
                args.update(
                    quantile_hit=np.mean((y[i] >= Q[0, i]) & (y[i] <= Q[1, i])),
                    quantile_width=np.mean(Q[1, i] - Q[0, i]),
                )
            add(i, name, V[i], **args)
            for seed, p in zip(SEEDS, ps):
                add(i, name, p[i], mode="seed" + str(seed))
            if not is_event:
                continue
            ev = decode(prob[i], cnt[i], density[i])
            truth = spikes(y[i])
            lo, hi, med = [qidx(first[i], q) for q in [0.05, 0.95, 0.5]]
            args.update(
                prob=prob[i],
                rate=cnt[i],
                count_nll=cnt[i]
                - len(truth) * np.log(max(1e-9, cnt[i]))
                + gammaln(len(truth) + 1),
                expected_mae=abs(len(truth) - cnt[i]),
                first_nll=-np.log(max(1e-30, first[i, truth[0]]))
                if len(truth)
                else np.nan,
                lat_width=0.5 * (hi - lo),
                lat_hit=float(lo <= truth[0] <= hi) if len(truth) else np.nan,
                first_mae=abs(med - truth[0]) * 0.5 if len(truth) else np.nan,
            )
            add(i, name, V[i], "events", ev, **args)
            z = lib[i // 2][1]
            v = hybrid(
                V[i], ev, z["a"][i % 2 - 2], z["a"][:3], z["y"][:3, :128], adex[i]
            )
            add(i, name, v, "hybrid")
    write(P / f"{scope}_scores.csv", rows)
    summarize(pd.DataFrame(rows), scope)


def summarize(g, scope):
    ref = g[g.model == "fitted"].groupby("donor").rmse.mean()
    out = []
    for (m, k), v in g.groupby(["model", "mode"]):
        per = v.groupby("donor").mean(numeric_only=True)
        d = per.rmse - ref
        lo, hi = ci(d)
        row = dict(
            model=m, mode=k, n=len(v), donors=len(per), delta=d.mean(), lo=lo, hi=hi
        )
        for col in [
            "rmse",
            "rel",
            "sub",
            "count_mae",
            "latency",
            "f0.5",
            "f1",
            "f2",
            "f5",
            "voltage_nll",
            "crps",
            "count_nll",
            "expected_mae",
            "first_nll",
            "lat_width",
            "lat_hit",
            "first_mae",
            "quantile_hit",
            "quantile_width",
        ]:
            if col in per:
                row[col] = per[col].mean()
        pos = v["count"] > 0
        pred = v.pred > 0
        tp = sum(pos & pred)
        row.update(
            precision=division(tp, pred.sum()),
            recall=division(tp, pos.sum()),
            occurrence=division(2 * tp, pos.sum() + pred.sum()),
            both_silent=sum(~pos & ~pred),
            spiking=sum(pos),
            latency_defined=v.latency.count(),
            silent_rmse=v[~pos].groupby("donor").rmse.mean().mean(),
            active_rmse=v[pos].groupby("donor").rmse.mean().mean(),
        )
        if v.prob.notna().all():
            p = np.clip(v.prob.values.astype(float), 1e-7, 1 - 1e-7)
            a = pos.values.astype(float)
            bins = np.floor(10 * p)
            row.update(
                brier=np.mean((a - p) ** 2),
                auroc=roc_auc_score(a, p) if len(set(a)) > 1 else np.nan,
                ap=average_precision_score(a, p) if a.sum() else np.nan,
                nll=-np.mean(a * np.log(p) + (1 - a) * np.log1p(-p)),
                ece=sum(abs((p - a)[bins == i].sum()) for i in range(10)) / len(p),
            )
        out.append(row)
    write(P / f"{scope}_summary.csv", out)


if __name__ == "__main__":
    runs = []
    for j in JOBS:
        for s in SEEDS:
            d = t.load(C / f"{label(j)}-{s}.pt", weights_only=True)
            runs.append(
                dict(
                    job=label(j),
                    seed=s,
                    params=d["params"],
                    seconds=d["seconds"],
                    loss=d["history"][-1][1],
                )
            )
    write(P / "runs.csv", runs)
    groups = split()
    for name in ["cal", "evaluation"]:
        evaluate(groups[name], name)
