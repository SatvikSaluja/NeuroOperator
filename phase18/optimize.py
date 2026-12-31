from hh import *

sys.path.insert(0, str(C / "extras"))
import cma

assert cma.__version__ == "4.4.0"
lo = np.array([0.25, 0.8, 0.8])
hi = np.array([2, 1.2, 1.2])


def solve(a, y, first, index):
    R = rc(a[:3], y[:3], 128, 128)[2]
    base = baseline(y)
    ncall = 0

    def simulate(q, i):
        nonlocal ncall
        ncall += 1
        v = np.empty(128)
        call(a[i] * R * q[0], q[1], q[2], v)
        return v - v[:15].mean() + base[i]

    def resid(q):
        return np.concatenate([simulate(q, i) - y[i, :128] for i in range(3)])

    def jac(q, r):
        eps = np.where(q + 1e-4 > hi, -1e-4, 1e-4)
        return np.stack(
            [(resid(q + delta) - r) / e for delta, e in zip(np.diag(eps), eps)], 1
        )

    params = []
    p = {}
    for model in ["grid", "regularized", "sensitivity", "cma"]:
        guard()
        ncall = 0
        x = first.copy()
        r = resid(x)
        steps = 0
        if model == "cma":
            start = np.clip((x - lo) / (hi - lo), 0.001, 0.999)
            opt = cma.CMAEvolutionStrategy(
                start,
                0.15,
                dict(
                    seed=1800 + index, popsize=7, verbose=-9, verb_log=0, bounds=[0, 1]
                ),
            )
            for _ in range(5):
                U = opt.ask()
                loss = []
                for z in U:
                    w = lo + (hi - lo) * z
                    v = resid(w)
                    loss.append(v @ v)
                    if v @ v < r @ r:
                        x, r = w, v
                        steps += 1
                opt.tell(U, loss)
        elif model != "grid":
            damp = 10.0
            for k in range(7):
                J = jac(x, r)
                if k == 0:
                    _, s, V = np.linalg.svd(J, full_matrices=False)
                    B = (
                        np.eye(3) * 100
                        if model == "regularized"
                        else V.T @ np.diag(100 * (1 + 9 / (1 + s * s / 100))) @ V
                    )
                shift = np.linalg.solve(
                    J.T @ J + B + np.eye(3) * damp, J.T @ r + B @ (x - 1)
                )
                w = np.clip(x - shift, lo, hi)
                v = resid(w)
                if v @ v + (w - 1) @ B @ (w - 1) < r @ r + (x - 1) @ B @ (x - 1):
                    x, r = w, v
                    steps += 1
                    damp *= 0.5
                else:
                    damp *= 10
        calls = ncall
        s = np.linalg.svd(jac(x, r), compute_uv=False)
        params.append(
            dict(
                model=model,
                calls_after_grid=calls,
                diagnostic_calls=ncall - calls,
                accepted=steps,
                loss=r @ r,
                scale=x[0],
                Na=x[1],
                K=x[2],
                s1=s[0],
                s2=s[1],
                s3=s[2],
                edge=sum(np.minimum(x - lo, hi - x) <= (hi - lo) * 0.01),
            )
        )
        p[model] = np.stack([simulate(x, j) for j in [-2, -1]])
    return p, params


logs = []
rows = []
pars = pd.read_csv(P / "hh_parameters.csv").query("model=='hh'").set_index("donor")
for i, (r, z) in enumerate(cells()):
    d = r["donor"]
    f = C / f"opt{d}.npz"
    log = C / f"opt{d}.csv"
    if not f.exists():
        out, meta = solve(
            z["a"], z["y"], pars.loc[d, ["scale", "Na", "K"]].to_numpy(float), i
        )
        np.testing.assert_allclose(
            out["grid"], np.load(C / f"hh{d}.npz")["hh"], rtol=0, atol=1e-7
        )
        write(log, [dict(donor=d, **v) for v in meta])
        save(f, **out)
    with log.open() as g:
        logs.extend(csv.DictReader(g))
    with np.load(f) as predictions:
        for m, p in predictions.items():
            for j in [-2, -1]:
                rows.append(
                    dict(
                        model=m,
                        donor=d,
                        sweep=r["order"][j],
                        fit=64,
                        end=64,
                        section="within",
                        **stats(z["y"][j, :128], p[j]),
                    )
                )
write(P / "optimization.csv", logs)
write(P / "opt_scores.csv", rows)
summarize(
    pd.DataFrame(rows),
    pd.read_csv(P / "passive_scores.csv").query("model=='fitted'"),
    "opt",
)
