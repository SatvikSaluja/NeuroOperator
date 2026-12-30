from evaluate import *
from scipy.optimize import minimize

sys.path.insert(0, "phase14/fitting")
from methods import Search


def compare(system, i):
    out = C / f"opt-{system}-{i}.csv"
    if out.exists():
        return
    guard()
    st = "id" if i < 2000 else "shift"
    z = loadnp(C / f"{system}-{i}-0.5-64.npz")
    d = dims[system]
    a, b = anchor(i, d)
    sd = noise(system)
    measured = z["obs"] + sd * np.random.default_rng(156000 + i).normal(
        size=z["obs"].shape
    )
    group = policies(system)["joint"]
    k = choose(group, a, measured[0])
    net = infer(group, a, measured[0], k, measured[k])
    B = z["J"][[0, k]].reshape(-1, d) / sd
    r = (measured - z["y"])[[0, k]].flatten() / sd
    F = B.T @ B + 1600 * np.eye(d)
    v = B.T @ r
    beta = np.linalg.solve(F, v)
    rows = []

    def put(method, seed, delta, n, success=True):
        rows.append(
            dict(
                system=system,
                study=st,
                i=i,
                k=k,
                method=method,
                seed=seed,
                queries=n,
                mae=np.abs(a + delta - b).mean(),
                success=success,
            )
        )

    put("ridge", 0, beta, 0)
    put("posterior_net", 0, net - a, 0)

    def cost(q):
        return 0.5 * q @ F @ q - q @ v, F @ q - v

    fit = minimize(
        cost,
        np.zeros(d),
        jac=True,
        bounds=[(-0.1, 0.1)] * d,
        method="L-BFGS-B",
        options=dict(maxfun=256),
    )
    put("lbfgsb", 0, fit.x, fit.nfev, fit.success)
    for seed in seeds:
        for method in ["cma", "bo", "abc"]:
            alg = Search(method, d, seed)
            while alg.j < 256:
                x = alg.ask()
                alg.tell(x, [cost(0.2 * (q - 0.5))[0] for q in x])
            put(method, seed, 0.2 * (alg.history[0][1] - 0.5), alg.j)
    write(out, rows)


def stress():
    out = []
    diff = []
    for i in range(1000, 1016):
        a, b = anchor(i, 10)
        z = loadnp(C / f"hnn-{i}-0.5-64.npz")
        r = loadnp(C / f"stress{i}.npz")
        np.testing.assert_allclose(z["obs"], r["base"], atol=1e-5, rtol=0)
        J = z["J"]
        with (P / "raw/hnn-fno-choices.csv").open() as f:
            k = next(
                int(row["choice"])
                for row in csv.DictReader(f)
                if row["method"] == "calibrated"
                and row["mode"] == "base"
                and int(row["i"]) == i
                and row["study"] == "id"
            )
        B = J[[0, k]].reshape(-1, 10)
        F = B.T @ B + 1600 * np.eye(10)
        for key, obs in r.items():
            # Frozen forecast at the true parameters is an oracle diagnostic.
            pred = []
            for seed in seeds:
                m, state = fit("hnn", "fno", seed)
                with t.no_grad():
                    pred.append(
                        (
                            m(tensor(np.tile(b, (5, 1))), tensor(protocol()[1:]))
                            * state["sd"]
                            + state["mu"]
                        ).numpy()
                    )
            v = np.mean(pred, 0)
            eps = np.random.default_rng(156000 + i).normal(size=obs.shape)
            delta = np.linalg.solve(F, B.T @ (obs + eps - z["y"])[[0, k]].flatten())
            e = abs(a + delta - b)
            out.append(
                dict(
                    stress=key,
                    i=i,
                    k=k,
                    **metrics(obs[1:], v, 0.5, True),
                    mae3=e[:3].mean(),
                    mae10=e.mean() if key != "basket" else np.nan,
                )
            )
    for arm in ["basket", "start"]:
        for metric in [
            "rmse",
            "rel",
            "f1_1",
            "f1_0.5",
            "mae3" if arm == "basket" else "mae10",
        ]:

            def group(k):
                return np.array([r[metric] for r in out if r["stress"] == k])

            x = group(arm) - group("base")
            mean, lo, hi = ci(x)
            diff.append(
                dict(
                    stress=arm,
                    metric=metric,
                    n=np.isfinite(x).sum(),
                    mean=mean,
                    lo=lo,
                    hi=hi,
                )
            )
    write(P / "stress.csv", out)
    write(P / "stress_diff.csv", diff)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "stress":
            stress()
            continue
        for i in [*range(1000, 1024), *range(2000, 2016)]:
            compare(name, i)
        print(name, flush=True)
        rows = []
        delta = []
        for f in sorted(C.glob(f"opt-{name}-*.csv")):
            with f.open() as g:
                rows.extend(csv.DictReader(g))
        for study in ["id", "shift"]:
            for method in ["posterior_net", "lbfgsb", "cma", "bo", "abc"]:

                def block(m):
                    data = {}
                    for r in rows:
                        if r["study"] == study and r["method"] == m:
                            data.setdefault(r["i"], []).append(float(r["mae"]))
                    return np.array([np.mean(data[i]) for i in sorted(data)])

                mean, lo, hi = ci(block(method) - block("ridge"))
                delta.append(
                    dict(
                        system=name,
                        study=study,
                        method=method,
                        minus="ridge",
                        mean=mean,
                        lo=lo,
                        hi=hi,
                    )
                )
        write(P / f"opt-{name}.csv", rows)
        write(P / f"opt-{name}-diff.csv", delta)
