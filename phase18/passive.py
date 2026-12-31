from common18 import *
from scipy.optimize import nnls
from itertools import combinations
from functools import lru_cache

H = [128, 256, 512, 1024, 2048, 2016]


def baseline(Y):
    return Y[:, :15].mean(1)


def drive(n, tau):
    t = np.maximum(0, (np.arange(n) - 15) * 0.5)
    return -np.expm1(-np.minimum(t, 1000) / tau) * np.exp(
        -np.maximum(t - 1000, 0) / tau
    )


def rc(a, z, h, length, tau=None):
    b = baseline(z)
    p = z[:, :h] - b[:, None]
    trials = []
    for T in [tau] if tau else [5, 10, 15, 20, 30, 50]:
        d = a[:, None] * drive(h, T)
        r = max(0, float((d * p).sum() / (d * d).sum()))
        trials.append((np.sum((r * d - p) ** 2), T, r))
    _, t, r = min(trials, key=lambda z: z[0])
    return drive(length, t) * r, t, r


def fit(a, Y, test, h, n):
    # Only fit voltages and query amplitudes are available here.
    z = Y[:, :h] - baseline(Y)[:, None]
    A = a[:, None]
    b = test[:, None]
    grid = [2, 5, 10, 15, 20, 30, 50, 100, 250]
    G = np.stack([drive(n, t) for t in grid], 1)
    response, t, r = rc(a, Y, h, n)
    linear = (a @ z) / (a @ a)
    result = {
        "rest": np.zeros((len(test), n)),
        "linear": b * np.pad(linear, (0, n - h), mode="edge"),
        "passive": b * rc(a, Y, h, n, 15)[0],
        "fitted": b * response,
    }
    silent = Y[:, :h].max(1) < 0
    result["silent_fit"] = b * (
        rc(a[silent], Y[silent], h, n)[0] if silent.any() else response
    )

    # Sufficient statistics for weighted exponential regression across amplitudes
    def combo(ids, sign=1):
        B = G[:, ids].copy()
        B[:, -1] *= sign
        coeff, _ = nnls(B[:h], linear, maxiter=500)
        p = B @ coeff
        return np.linalg.norm(p[:h] - linear), p

    for name, pairs, sgn in [
        ("double", combinations(range(1, 7), 2), 1),
        ("multi", [list(range(9))], 1),
        ("sag", [(i, j) for i in range(1, 6) for j in range(6, 9)], -1),
    ]:
        result[name] = (
            b * min([combo(list(ids), sgn) for ids in pairs], key=lambda q: q[0])[1]
        )
    drift = (np.arange(n) - 7) * 0.5
    D = np.broadcast_to(drift[:h], z.shape)
    opts = []
    for j in range(1, 7):
        X = A * G[:h, j]
        slope = (D * z).sum() / (D * D).sum()
        W = X - D * (X * D).sum() / (D * D).sum()
        res = max(0, (W * z).sum() / (W * W).sum())
        k = (D * (z - res * X)).sum() / (D * D).sum()
        opts.append(
            (np.linalg.norm(z - X * res - D * k), b * G[:, j] * res + drift * k, k)
        )
    _, result["drift"], k = min(opts, key=lambda q: q[0])
    return result, dict(
        tau=t,
        R=r,
        C_pF=1000 * t / r if r > 0 else np.nan,
        g_nS=1000 / r if r > 0 else np.nan,
        drift=k,
        rest_fit=baseline(Y).mean(),
        silent_fit=int(silent.sum()),
    )


def run():
    pars = []
    runs = []
    for r, z in cells():
        a, y = z["a"], z["y"]
        d = r["donor"]
        f = C / f"passive{d}.npz"
        if f.exists():
            continue
        pred = {}
        params = []
        for h in H:
            predictions, pr = fit(a[:3], y[:3], a[-2:], h, y.shape[1])
            for key, p in predictions.items():
                pred[f"{key}_{h}"] = p + baseline(y[-2:])[:, None]
            params.append(dict(donor=d, h=h, **pr))
        write(C / f"pars{d}.csv", params)
        save(f, **pred)
    for r, z in cells():
        with open(C / f"pars{r['donor']}.csv") as g:
            pars.extend(csv.DictReader(g))
    write(P / "parameters.csv", pars)


if __name__ == "__main__":
    run()
