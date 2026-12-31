"""Mechanism check with frozen voltage and the eight event-policy combinations."""

from itertools import product
from online import (
    out,
    fit,
    heads,
    t,
    JOBS,
    SEEDS,
    np,
    pd,
    decode,
    window_decode,
    spikes,
    TOLS,
    write,
)
from decoder import match, guard


def test(run):
    meta, z, y, cal, forests = run
    neural = heads(JOBS[5], t.Tensor(z["x"]), z["b"][:, None])
    trials = []
    for i, r in enumerate(meta.to_dict("records")):
        if i % 50 == 0:
            guard()
        a, u, q = cal[i]
        truth = spikes(y[i])
        gap = min(abs(a - q)) * 1000
        exact = int(round(q * 1000, 1) in [round(h * 1000, 1) for h in a])
        for seed in ["mean", *map(str, SEEDS)]:
            tag = "" if seed == "mean" else seed
            _, p, c, d, _ = [v[i] for v in neural[seed]]
            f = forests["full" + tag][i]
            for count, mass, rule in product("NF", "NF", "GW"):
                occ, rate = (p, c) if count == "N" else f[:2] / 2
                density = d if mass == "N" else f[2:130]
                ev = (
                    decode(occ, rate, density)
                    if rule == "G"
                    else window_decode(
                        max(1, round(rate)) if occ >= 0.5 else 0, density
                    )
                )
                record = dict(
                    **r,
                    seed=seed,
                    policy=count + mass + rule,
                    gap=gap,
                    exact=exact,
                    n=len(truth),
                    k=len(ev),
                    times=" ".join(map(str, ev)),
                )
                for tol in TOLS:
                    record["tp" + str(tol)] = match(truth, ev, tol * 2)
                trials.append(record)
    return trials


def aggregate(g):
    scores = []
    contrasts = []
    for (scope, mode, seed), group in g.groupby(["scope", "mode", "seed"]):
        parts = {"all": group}
        if mode == "rolling":
            parts.update(
                near=group[group.gap <= 20 + 1e-8], far=group[group.gap > 20 + 1e-8]
            )
        for part, df in parts.items():
            if not len(df):
                continue
            args = dict(scope=scope, mode=mode, seed=seed, part=part)
            base = df[df.policy == "NNG"]
            donors = sorted(base.donor.unique())
            draws = np.random.default_rng(19001).multinomial(
                len(donors), np.full(len(donors), 1 / len(donors)), size=10000
            )
            distributions = {}
            for policy, x in df.groupby("policy"):
                assert len(x) == len(base)
                total = x.n + x.k
                row = dict(
                    **args,
                    policy=policy,
                    donors=len(donors),
                    n=len(x),
                    exact=x.exact.sum(),
                    truth=x.n.sum(),
                    pred=x.k.sum(),
                )
                for tol in TOLS:
                    matches = x["tp" + str(tol)]
                    row["pooled" + str(tol)] = (
                        2 * matches.sum() / total.sum() if total.sum() else np.nan
                    )
                    row["f" + str(tol)] = (
                        (2 * matches / total).groupby(x.donor).mean().mean()
                    )
                scores.append(row)
                den = total.groupby(x.donor).sum().reindex(donors).values
                num = (2 * x.tp2).groupby(x.donor).sum().reindex(donors).values
                bot = draws @ den
                dist = np.divide(
                    draws @ num, bot, out=np.full(len(bot), np.nan), where=bot > 0
                )
                distributions[policy] = (row["pooled2"], dist)
            for target, (point, samp) in distributions.items():
                refs = {"NNG", "NNW"}
                for i, letter in enumerate("FFW"):
                    if target[i] == letter:
                        refs.add(target[:i] + "NNG"[i] + target[i + 1 :])
                for ref in sorted(refs - {target}):
                    v, b = distributions[ref]
                    delta = samp - b
                    ok = np.isfinite(delta)
                    lo, hi = (
                        np.quantile(delta[ok], [0.025, 0.975])
                        if ok.any()
                        else (np.nan, np.nan)
                    )
                    contrasts.append(
                        dict(
                            **args,
                            policy=target,
                            ref=ref,
                            delta=point - v,
                            lo=lo,
                            hi=hi,
                            valid=ok.sum(),
                        )
                    )
    write(out / "cross.csv", scores)
    write(out / "cross_pairs.csv", contrasts)


if __name__ == "__main__":
    raw = pd.DataFrame([r for run in fit() for r in test(run)])
    orig = pd.read_csv(
        out / "online_trials.csv", dtype={"donor": str}, keep_default_na=False
    )
    for code, method in [("FFW", "full"), ("NNG", "split")]:
        u = raw[raw.policy == code].copy()
        u["method"] = method + u.seed.replace({"mean": ""})
        u["donor"] = u.donor.astype(str)
        ix = ["donor", "mode", "sweep", "method"]
        expected = orig.set_index(ix).loc[u.set_index(ix).index]
        assert (expected.event_events.to_numpy() == u.times.to_numpy()).all()
    raw.drop(columns=["fit"]).to_csv(out / "cross_trials.csv", index=False)
    aggregate(raw)
