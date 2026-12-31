"""Freeze all choices before querying poststimulus voltage. See PLAN G."""

from oracle import out, readlib
from test19 import (
    P,
    C,
    SEEDS,
    JOBS,
    t,
    loadnet,
    inputs,
    event,
    spikes,
    match,
    decode,
    measure,
    controls,
    hybrid,
    ids,
    guard,
    ci,
    write,
    split,
    features,
)
import numpy as np
import pandas as pd

TOLS = [0.5, 1, 2, 5]


def window_decode(n, mass):
    # DP for a fixed number of disjoint tolerance windows. Drop prestep mass.
    if not n:
        return np.empty(0, int)
    n = min(13, n)
    scores = np.convolve(np.r_[np.zeros(16), mass[16:]], np.ones(9), "same")[16:]
    dp = np.full((n + 1, len(scores) + 1), -np.inf)
    dp[0] = 0
    for k in range(1, n + 1):
        for j, val in enumerate(scores, 1):
            dp[k, j] = max(dp[k, j - 1], dp[k - 1, max(0, j - 9)] + val)
    ans = []
    j = len(scores)
    while n:
        assert j > 0
        if dp[n, j] == dp[n, j - 1]:
            j -= 1
        else:
            ans.append(j + 15)
            j = max(0, j - 9)
            n -= 1
    return np.array(ans[::-1])


def first_decode(n, mass, first):
    if not n:
        return np.empty(0, int)
    v = mass.copy()
    v[:16] = -np.inf
    result = [16 + np.argmax(first[16:])]
    for _ in range(n - 1):
        k = result[-1]
        v[k - 3 : k + 4] = -np.inf
        result.append(v.argmax())
    return np.sort(result)


def insert(v, ev, source):
    # Original taper, width, order, source alignment and bounds; no warping.
    p = v.copy()
    for k in ev:
        trace, j = source(k)
        for h in range(-3, 4):
            if 0 <= k + h < len(v) and 0 <= j + h < len(trace):
                a = abs(h) / 3
                p[k + h] = a * p[k + h] + (1 - a) * trace[j + h]
    return p


def template(a, y, q, ad):
    candidates = [(abs(q - b), j) for j, b in enumerate(a) if len(spikes(y[j]))]
    src = y[min(candidates)[1]] if candidates else ad
    if not len(spikes(src)):
        src = np.array([-65, -60, -38, 30, -20, -60, -65])
    return src, spikes(src)[0]


@t.no_grad()
def heads(job, x, b):
    heads = []
    for seed in SEEDS:
        v, o = loadnet(job, seed)(x)
        l, c, d, f = event(v, o, job[0])
        heads.append(
            [
                v.numpy() * 20 + b,
                l.sigmoid().numpy(),
                c.numpy(),
                d.exp().numpy(),
                f.exp().numpy(),
            ]
        )
    return {
        **dict(zip(map(str, SEEDS), heads)),
        "mean": [np.mean(z, axis=0) for z in zip(*heads)],
    }


def stats(y, v, times=None):
    a = spikes(y)
    b = spikes(v) if times is None else times
    return dict(
        **measure(y, v, b),
        mse=np.mean((y - v) ** 2),
        **{"match" + str(h): match(a, b, 2 * h) for h in TOLS},
        events=" ".join(map(str, b)),
    )


def diagnostic(y, v, ev, density, src):
    truth = spikes(y)

    def empirical(k):
        if not len(truth):
            return src
        return y, truth[np.argmin(abs(truth - k))]

    count = decode(float(len(truth) > 0), len(truth), density)
    assert len(count) == len(truth)
    return dict(
        count_only=insert(v, count, lambda _: src),
        true_events=insert(v, truth, lambda _: src),
        true_shape=insert(v, ev, empirical),
        both=insert(v, truth, empirical),
    )


def run(scope, lib, alpha):
    x, ys, b = inputs(lib)
    base = heads(JOBS[0], x, b)
    nets = heads(JOBS[5], x, b)
    saved = np.load(C / f"pred-{scope}-multi.npz")
    for name, arr in zip(["v", "prob", "cnt", "density", "first"], nets["mean"]):
        np.testing.assert_allclose(arr, saved[name], atol=1e-6)
    old = pd.read_csv(P / f"{scope}_scores.csv", dtype={"donor": str})
    arch = old.query("mode=='hybrid' and model=='multi-96-96-24-300-0'").set_index(
        ["donor", "sweep"]
    )
    adex = controls(lib)[2]
    rows = []
    fit = []
    for i, meta in enumerate(ids(lib)):
        guard()
        r, z = lib[i // 2]
        j = i % 2 - 2
        assert len(set(r["order"])) == len(r["order"])
        a = z["a"][:3]
        cal = z["y"][:3, :128]
        q = z["a"][j]
        y = ys[i]
        np.testing.assert_array_equal(y, saved["y"][i])
        # Regenerate network inputs using only the fitting sweeps and query baseline.
        np.testing.assert_allclose(
            features(a, cal, q, y[:15].mean())[0], x[i].numpy(), atol=1e-6
        )
        src = template(a, cal, q, adex[i])

        def shape(_):
            return src

        for seed, net in nets.items():
            v, p, c, d, ft = [u[i] for u in net]
            mse = base[seed][0][i]
            ev = decode(p, c, d)
            k = len(ev)
            orig = insert(v, ev, shape)
            np.testing.assert_array_equal(orig, hybrid(v, ev, q, a, cal, adex[i]))
            if seed == "mean":
                ref = arch.loc[str(meta["donor"]), meta["sweep"]]
                np.testing.assert_allclose(
                    ref.rmse, measure(y, orig)["rmse"], atol=1e-5
                )
            if scope == "cal":
                if seed == "mean":
                    fit.append([np.dot(y - v, orig - v), np.dot(orig - v, orig - v)])
                continue
            w = window_decode(k, d)
            first = first_decode(k, d, ft)

            def add(name, trace, times=None):
                row = dict(
                    scope=scope, seed=seed, **meta, model=name, **stats(y, trace, times)
                )
                rows.append(row)

            add("voltage", v)
            add("mse", mse)
            add("greedy", orig)
            add("window", insert(v, w, shape))
            add("first", insert(v, first, shape))
            add("split_greedy", mse, ev)
            add("split_window", mse, w)
            if seed == "mean":
                delta = sum(d[l] * (insert(v, [l], shape) - v) for l in range(16, 128))
                add("soft", v + c * delta / d[16:].sum())
                add("shrink", v + alpha * (orig - v))
                for name, trace in diagnostic(y, v, ev, d, src).items():
                    add(name, trace)
    if scope == "cal":
        num, den = np.sum(fit, axis=0)
        result = np.clip(num / den, 0, 1)
        write(out / "shrink.csv", [dict(n=len(fit), num=num, den=den, alpha=result)])
        return result
    # Only model outputs and derived scores are persisted. No oracle traces exported.
    return rows


def summarize(rows):
    g = pd.DataFrame(rows)
    write(out / "decoder_trials.csv", rows)
    results = []
    contrasts = []
    for (scope, seed), u in g.groupby(["scope", "seed"]):
        for m, q in u.groupby("model"):
            z = q.groupby("donor").mean(numeric_only=True)
            metrics = ["rmse", "rel", "mse", "sub", "count_mae"] + [
                "f" + str(h) for h in TOLS
            ]
            micro = {
                "pooled" + str(h): 2
                * q["match" + str(h)].sum()
                / (q["count"] + q.pred).sum()
                for h in TOLS
            }
            results.append(
                dict(
                    scope=scope,
                    seed=seed,
                    model=m,
                    donors=len(z),
                    defined=z.f2.count(),
                    sweeps=len(q),
                    pred=q.pred.sum(),
                    observed=q["count"].sum(),
                    **micro,
                    **z[metrics].mean().to_dict(),
                )
            )
            if m == "greedy":
                continue
            for metric, reference in [
                ("rmse", "voltage"),
                ("rmse", "greedy"),
                ("f2", "greedy"),
            ]:
                if m == reference:
                    continue
                ref = u[u.model == reference].groupby("donor")[metric].mean()
                diff = (z[metric] - ref).dropna()
                lo, hi = ci(diff)
                contrasts.append(
                    dict(
                        scope=scope,
                        seed=seed,
                        model=m,
                        reference=reference,
                        metric=metric,
                        paired=len(diff),
                        delta=diff.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    write(out / "decoder.csv", results)
    write(out / "decoder_pairs.csv", contrasts)


if __name__ == "__main__":
    lib = split()
    s = pd.read_csv(P / "split.csv")
    assert s.donor.is_unique and s.cell.is_unique
    for d in s.query("role=='train'").donor:
        with np.load(C / f"input{d}.npz") as f:
            assert (np.diff(np.sort(f["ids"], axis=1), axis=1) > 0).all()
    alpha = run("cal", lib["cal"], None)
    summarize(
        run("evaluation", lib["evaluation"], alpha)
        + run("replicate", readlib("replicate"), alpha)
    )
