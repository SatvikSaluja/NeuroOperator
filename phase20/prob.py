from oracle import *
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import precision_recall_curve, f1_score
from scipy.stats import poisson, nbinom
from scipy.optimize import minimize
from scipy.special import expit, softmax


def train():
    rows = pd.read_csv(P / "split.csv").query("role=='train'")
    fields = []
    for d in rows.donor:
        with np.load(C / f"input{d}.npz") as f:
            fields.append(tuple(f[k] for k in ["x", "y", "b", "e"]))
    return tuple(np.concatenate(q) for q in zip(*fields))


def feats(x):
    return x[:, -1, [0, 2, 3, 4, 5, 7, 8, 9]].astype(float)


def grid(x):
    u = np.arange(128) / 128
    return np.column_stack(
        [x.repeat(128, axis=0), np.tile(u, len(x)), np.tile(u * u, len(x))]
    )


def metrics(y, p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return dict(
        n=len(p),
        brier=np.mean((p - y) ** 2),
        nll=-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)),
        ap=average_precision_score(y, p),
        occ_f1=f1_score(y, p >= 0.5),
        ece=sum(abs((p - y)[(10 * p).astype(int) == j].sum()) for j in range(10))
        / len(p),
    )


def causal():
    data = []
    for role, lib in split().items():
        if role not in ["train", "evaluation"]:
            continue
        for r, z in lib:
            prev = 0
            last = 0
            rest = None
            for k, i in enumerate(
                sorted(
                    range(len(z["a"])), key=lambda j: int(r["order"][j].split("_")[-1])
                )
            ):
                v = z["y"][i, :128]
                b = v[:15].mean()
                n = len(spikes(v))
                data.append(
                    [
                        role == "train",
                        int(n > 0),
                        z["a"][i],
                        b,
                        v[:15].std(),
                        k,
                        prev,
                        last,
                        0 if rest is None else b - rest,
                        int(r["kind"] == "5_spiny"),
                    ]
                )
                prev = n
                last = z["a"][i]
                rest = b
    a = np.array(data)
    mask = a[:, 0] == 1
    results = []
    for j, name in zip(
        [3, 4, 5, 6, 8, 9, 10],
        ["current", "rest", "sd", "rank", "previous", "drift", "type"],
    ):
        x = StandardScaler().fit(a[mask, 2:j]).transform(a[:, 2:j])
        p = LogisticRegression().fit(x[mask], a[mask, 1]).predict_proba(x[~mask])[:, 1]
        results.append(dict(through=name, **metrics(a[~mask, 1], p)))
    write(out / "history.csv", results)


def main():
    X, _, _, e = train()
    scale = StandardScaler().fit(feats(X))
    x = scale.transform(feats(X))
    del X
    n = e.sum(1)
    a = n > 0
    i = e.argmax(1)
    h = e.sum(0)
    logit = LogisticRegression().fit(x, a)
    pois = PoissonRegressor(alpha=0.1).fit(x, n)
    v = np.column_stack([np.ones(len(x)), x])

    def loss(w):
        l = v @ w
        return np.mean((1 + n) * np.logaddexp(l, 0) - n * l) + 0.05 * (w[1:] ** 2).sum()

    nb = minimize(loss, np.zeros(v.shape[1]), method="BFGS")
    assert nb.success
    gmm = GaussianMixture(2, random_state=2001, reg_covar=1e-4).fit(
        np.column_stack([x[a], i[a] / 128])
    )
    mask = (np.arange(128) <= np.where(a, i, 127)[:, None]).ravel()
    hazard = LogisticRegression(max_iter=300).fit(grid(x)[mask], e.ravel()[mask])
    hist = np.bincount(i[a], minlength=128) + 1
    rows = []
    curves = []
    raw = []
    for s, lib in [
        ("evaluation", split()["evaluation"]),
        ("replicate", readlib("replicate")),
    ]:
        guard()
        X, Y, B = inputs(lib)
        z = scale.transform(feats(X.numpy()))
        m = len(z)
        counts = np.array([len(spikes(y)) for y in Y])
        A = counts > 0
        first = np.array([spikes(y)[0] if len(spikes(y)) else 0 for y in Y])

        def score(name, p, mass=None, dist=None):
            if mass is None:
                mass = np.tile(hist, (m, 1))
            mass = mass / mass.sum(1, keepdims=True)
            f = -np.log(np.maximum(1e-30, mass[np.arange(m), first]))
            near = (mass * (abs(np.arange(128) - first[:, None]) <= 4)).sum(1)
            prec, rec, thr = precision_recall_curve(A, p)
            curves.extend(
                dict(scope=s, model=name, precision=u, recall=w, threshold=j)
                for u, w, j in zip(prec, rec, thr)
            )
            for j, meta in enumerate(ids(lib)):
                raw.append(
                    dict(
                        **meta,
                        scope=s,
                        model=name,
                        observed=counts[j],
                        prob=p[j],
                        first_nll=f[j] if A[j] else np.nan,
                    )
                )
            rows.append(
                dict(
                    scope=s,
                    model=name,
                    **metrics(A.astype(int), p),
                    count_nll=-dist.logpmf(counts).mean()
                    if dist is not None
                    else np.nan,
                    first_nll=f[A].mean(),
                    mass2=near[A].mean(),
                    first90=np.mean(
                        [
                            qidx(t, 0.05) <= j <= qidx(t, 0.95)
                            for t, j in zip(mass[A], first[A])
                        ]
                    ),
                )
            )

        score("prevalence", np.full(m, a.mean()))
        p = logit.predict_proba(z)[:, 1]
        score("logistic", p)
        mu = pois.predict(z)
        score("poisson", -np.expm1(-mu), dist=poisson(mu))
        p0 = expit(-np.column_stack([np.ones(m), z]) @ nb.x)
        score("NB", 1 - p0, dist=nbinom(1, p0))
        u = grid(z)
        score(
            "mixture", p, softmax(gmm.score_samples(u[:, :-1]).reshape(m, 128), axis=1)
        )
        h = hazard.predict_proba(u)[:, 1].reshape(m, 128)
        mass = h * np.cumprod(np.column_stack([np.ones(m), 1 - h[:, :-1]]), axis=1)
        score("hazard", mass.sum(1), mass)
        for j in [5, 9]:
            prob, cnt, _, mass = predict(JOBS[j], X, B)[1]
            score(JOBS[j][0], prob.astype(float), mass, poisson(cnt))
    write(out / "prob.csv", rows)
    write(out / "pr.csv", curves)
    write(out / "prob_raw.csv", raw)
    causal()


if __name__ == "__main__":
    main()
