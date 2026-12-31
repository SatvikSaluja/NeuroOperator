from prob import *
from scipy.spatial.distance import pdist
from scipy.signal import lfilter
from sklearn.decomposition import PCA


def crps(p, y):
    return np.mean(abs(p - y)) - np.mean(
        np.sort(p, axis=0)
        * ((2 * np.arange(32) - 31) / 32).reshape((32,) + (1,) * (p.ndim - 1))
    )


def events(v):
    a = spikes(v)
    return len(a), a[0] / 2 if len(a) else 64, (a[1] - a[0]) / 2 if len(a) > 1 else 64


def score(w, y):
    l, h = np.quantile(w, [0.05, 0.95], axis=0)
    d = dict(
        crps=crps(w, y),
        energy=(np.linalg.norm(w - y, axis=1).mean() - pdist(w).sum() / 1024)
        / np.sqrt(128),
        coverage=np.mean((y >= l) & (y <= h)),
        width=(h - l).mean(),
        **measure(y, w.mean(0)),
    )
    for lag in [1, 4, 16]:
        a = np.sqrt(abs(w[:, lag:] - w[:, :-lag])).mean(0)
        d["vg" + str(lag)] = np.mean((a - np.sqrt(abs(y[lag:] - y[:-lag]))) ** 2)
    for k, u, v in zip(
        ["counts", "first", "isi"], np.array([events(p) for p in w]).T, events(y)
    ):
        d[k] = crps(u, v)
    return d


def main():
    rng = np.random.default_rng(2001)
    x, y, b, _ = train()

    def net(j, x, b):
        return predict(JOBS[j], t.tensor(x, dtype=t.float32), b[:, None])

    residual = []
    for i in range(0, len(x), 128):
        guard()
        s = slice(i, i + 128)
        residual.extend(y[s] * 20 + b[s, None] - net(0, x[s], b[s])[0].mean(0))
    R = np.array(residual, dtype=float)
    pca = PCA(8, random_state=2001).fit(R)
    mix = GaussianMixture(3, random_state=2001).fit(pca.transform(R))
    chol = np.linalg.cholesky(np.cov(R.T) + np.eye(128))
    r = R - R.mean(0)
    rho = (r[:, 1:] * r[:, :-1]).sum() / (r[:, :-1] ** 2).sum()
    noise = np.std(r[:, 1:] - rho * r[:, :-1], axis=0)
    refs = pd.read_csv(P / "repeat_model.csv").query("mode=='shared' and model=='mse'")
    orders = {
        z["cell"]: z["order"]
        for name in ["fresh", "shift"]
        for z in json.loads(Path(f"phase18/{name}_sources.json").read_text())
        if z["eligible"]
    }
    X = []
    Y = []
    B = []
    meta = []
    for row in refs.itertuples():
        with np.load(old / f"cell{row.cell}.npz") as z:
            for k in row.test.split():
                j = orders[row.cell].index(k)
                q, _, b = example(z, [0, 1, 2], j)
                X.append(q)
                Y.append(z["y"][j, :128])
                B.append(b)
                meta.append(dict(donor=row.donor, pA=row.pA, sweep=k))
    X = np.stack(X)
    B = np.array(B)
    ps = net(0, X, B)[0]
    _, _, mu, sd, w, _ = net(7, X, B)
    rows = []
    for j, y in enumerate(Y):
        if j % 32 == 0:
            guard()
        v = ps[:, j].mean(0)
        zz = rng.standard_normal((32, 128))
        ar = zz * np.r_[r[:, 0].std(), noise]
        ar = lfilter([1], [1, -rho], ar, axis=1)
        ids = rng.choice(3, 32, p=mix.weights_)
        latent = np.array(
            [rng.multivariate_normal(mix.means_[k], mix.covariances_[k]) for k in ids]
        )
        idx = (rng.random((32, 128)) > w[:, j].cumsum(0)[:, None, :]).sum(0).clip(0, 5)
        for name, samples in dict(
            ensemble=ps[rng.integers(3, size=32), j],
            operator=mu[idx, j, np.arange(128)] + sd[idx, j, np.arange(128)] * zz,
            ar=v + ar + R.mean(0),
            affine=v + zz @ chol.T,
            latent=v
            + pca.inverse_transform(zz[:, :8] * np.sqrt(pca.explained_variance_)),
            mixture=v + pca.inverse_transform(latent),
        ).items():
            rows.append(dict(**meta[j], model=name, **score(samples, y)))
    write(out / "draws.csv", rows)
    pd.DataFrame(rows).drop(columns="sweep").groupby(
        ["model", "donor", "pA"]
    ).mean().groupby(level=[0, 1]).mean().groupby(level=0).mean().to_csv(
        out / "paths.csv"
    )


if __name__ == "__main__":
    main()
