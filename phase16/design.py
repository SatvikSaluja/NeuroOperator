from library import *
from metrics import write, metrics
from intervals import ci
from sklearn.ensemble import ExtraTreesRegressor
from scipy.optimize import lsq_linear
import csv, resource

seeds = [11, 29, 67, 83, 97]


def schur(B, V, F):
    U = np.linalg.qr(V, mode="complete")[0][:, V.shape[1] :]
    return ld(B + F) - ld(B) - ld(U.T @ (B + F) @ U) + ld(U.T @ B @ U)


def order(B, V, F, name, k):
    out = []
    for _ in range(8):
        M = B + F
        if name == "D":
            q = ld(M)
        elif name == "A":
            q = -np.trace(np.linalg.inv(M), axis1=-1, axis2=-2)
        elif name == "E":
            q = np.linalg.eigvalsh(M)[:, 0]
        elif name == "schur":
            q = schur(B, V, F)
        else:
            q = gain(B, V, F)
        q[out] = -np.inf
        j = q.argmax()
        out.append(j)
        B = B + F[j]
    return np.array(out) + 1


def setup(n):
    a = np.stack([params(n, i)[0] for i in range(384)])
    # Same randomized partitions for every output. Full-depth trees with unique labels interpolate each bootstrap sample.
    W = np.stack(
        [
            ExtraTreesRegressor(n_estimators=16, bootstrap=True, random_state=s)
            .fit(a[:64], np.eye(64))
            .predict(a)
            for s in seeds
        ]
    )
    data = [dict(np.load(C / f"{n}-{i}.npz")) for i in range(64)]
    y = np.stack([r["y"][1:129] for r in data])
    J = np.stack([r["J"][1:129] for r in data])
    return W, y, J


def predict(i, W, Y, J):
    w = W[:, i]
    return (w @ Y.reshape(64, -1)).reshape(5, *Y.shape[1:]), (
        w @ J.reshape(64, -1)
    ).reshape(5, *J.shape[1:])


def fixed(n, k):
    with open(P / f"ceiling-{n}.csv") as f:
        r = [z for z in csv.DictReader(f) if z["split"] == "dev" and int(z["k"]) == k]
    single = int(r[0]["fixed"])
    chosen = list(map(int, r[1]["fixed"].split()))
    A = []
    D = []
    for i in range(64):
        F = np.load(C / f"{n}-{i}.npz")["F"]
        B, V = basis(F)
        A.append(V.T @ B @ V)
        D.append(V.T @ F[1 : k + 1] @ V)
    A, D = np.array(A), np.array(D)
    while len(chosen) < 8:
        s = ld((A + D[:, np.array(chosen) - 1].sum(1))[:, None] + D).mean(0)
        s[np.array(chosen) - 1] = -np.inf
        chosen.append(int(s.argmax() + 1))
    x = drives(n)[: k + 1]
    dist = np.linalg.norm(x[:, None] - x, axis=-1)
    diverse = [0]
    while len(diverse) < 9:
        diverse.append(dist[diverse].min(0).argmax())
    return single, np.array(chosen), np.array(diverse[1:])


def observations(n, i, z):
    return z["truth"] + np.random.default_rng(16100000 + i).normal(
        size=z["y"].shape
    ) * noise(n)


def solve(n, i, z, ids, obs, V):
    a, b = params(n, i)
    d = len(a)
    s = noise(n)
    M = z["J"][ids].reshape(-1, d) / s
    y = (obs[ids] - z["y"][ids]).flatten() / s
    H = M.T @ M + 1600 * np.eye(d)
    v = M.T @ y
    u = np.linalg.solve(H, v)
    bound = u
    if np.any((a + u < 0) | (a + u > 1)):
        L = np.linalg.cholesky(H)
        bound = lsq_linear(
            L.T, np.linalg.solve(L, v), bounds=(-a, 1 - a), method="bvls"
        ).x
    for name, step in [("ridge", u), ("bounded", bound)]:
        e = a + step - b
        yield (
            dict(
                estimator=name,
                mae=abs(e).mean(),
                parameter_rmse=np.sqrt(e @ e / d),
                weak=np.linalg.norm(e @ V),
                outside=int(np.any((a + step < 0) | (a + step > 1))),
                linear_holdout_rmse=np.mean(
                    (z["truth"][-1] - z["y"][-1] - z["J"][-1] @ step) ** 2
                )
                ** 0.5,
            ),
            a + step,
        )


def run(n):
    begin = time.monotonic()
    W, Y, J = setup(n)
    fixedsets = {k: fixed(n, k) for k in [32, 64, 128]}
    cost = time.monotonic() - begin
    for i in range(192, 384):
        guard()
        path = C / f"choices-{n}-{i}.csv"
        if path.exists():
            continue
        z = dict(np.load(C / f"{n}-{i}.npz"))
        obs = observations(n, i, z)
        F = z["F"]
        B, V = basis(F)
        start = time.perf_counter()
        G = info(n, predict(i, W, Y, J)[1].mean(0))
        predtime = time.perf_counter() - start
        rows = []
        checks = []
        for k, (single, fixedseq, diverse) in fixedsets.items():
            orders = {"fixed": fixedseq, "diverse": diverse}
            for s in seeds:
                orders["random" + str(s)] = (
                    np.random.default_rng(s + i * 1000).permutation(k)[:8] + 1
                )
            timings = {}
            for method in ["D", "E", "A", "projected", "schur", "learned"]:
                tic = time.perf_counter()
                orders[method] = order(
                    B, V, G[:k] if method == "learned" else F[1 : k + 1], method, k
                )
                timings[method] = time.perf_counter() - tic
            for count in [1, 2, 4, 8]:
                idx = orders["projected"][:count]
                optimum = gain(B, V, F[idx].sum(0))
                if count == 2:
                    l, r = np.triu_indices(k, 1)
                    sc = gain(B, V, F[l + 1] + F[r + 1])
                    j = sc.argmax()
                    optimum = sc[j]
                    orders["exact_pair"] = np.array([l[j] + 1, r[j] + 1])
                for method, seq in orders.items():
                    if method == "exact_pair" and count != 2:
                        continue
                    ids = [0] + (
                        [single]
                        if count == 1 and method == "fixed"
                        else list(seq[:count])
                    )
                    value = gain(B, V, F[ids[1:]].sum(0))
                    for stats, p in solve(n, i, z, ids, obs, V):
                        row = dict(
                            system=n,
                            i=i,
                            split="id" if i < 320 else "shift",
                            k=k,
                            count=count,
                            method=method,
                            ids=" ".join(map(str, ids)),
                            gain=value,
                            gap=optimum - value,
                            design_seconds=timings.get(method, 0),
                            predict_s=predtime if method == "learned" else 0,
                            **stats,
                        )
                        rows.append(row)
                        if k == 32 and count == 1 and i < 208 and n != "hnn":
                            checks.append((row, p))
        if checks:
            pred = simulate(
                n,
                np.stack([p for row, p in checks]),
                np.tile(drives(n)[-1], (len(checks), 1)),
                0.5,
            )
            write(
                C / f"holdout-{n}-{i}.csv",
                [
                    dict(**row, **metrics(z["truth"][-1:], v[None], 0.5, n == "hh"))
                    for (row, p), v in zip(checks, pred)
                ],
            )
        write(path, rows)
        if i % 16 == 0:
            print(n, i, flush=True)
    print(
        n,
        cost,
        time.monotonic() - begin,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    run(sys.argv[1])
