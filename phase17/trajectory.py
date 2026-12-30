from pilot import *
from scipy.optimize import least_squares
import csv


class Budget(Exception):
    pass


def optimize(method, M, v, y, simulate, scale, alpha, target=None):
    ticks = []
    calls = 0
    cpu = time.process_time()
    wall = time.monotonic()
    kind = (
        method
        if method in ("iso", "weak", "smooth")
        else ("smooth" if method == "updated" else "iso")
    )
    Q = scale * alpha * penalty(M, kind)
    L = np.linalg.cholesky(Q).T

    def raw(u):
        nonlocal calls
        if calls + 2 > 1024:
            raise Budget
        assert np.max(abs(u)) <= 0.150000001
        calls += 2
        return simulate(u)

    def evaluate(u, m):
        p = raw(u)
        r = p - y
        s = np.linalg.svd(m, compute_uv=False)
        ticks.append(
            dict(
                u=u.copy(),
                calls=calls,
                cpu=time.process_time() - cpu,
                wall=time.monotonic() - wall,
                loss=r @ r + u @ Q @ u,
                training=np.sqrt(np.mean(r * r)),
                rank=sum(s > s[0] * 1e-6),
                condition=s[0] / s[-1] if s[-1] else np.inf,
                gradient=np.linalg.norm(m.T @ r + Q @ u),
                step=np.linalg.norm(u - (ticks[-1]["u"] if ticks else 0)),
            )
        )
        return p

    def jac(u):
        if calls + 120 > 1024:
            raise Budget
        cols = []
        for h in np.eye(30) * 0.001:
            hi = np.minimum(u + h, 0.15)
            lo = np.maximum(u - h, -0.15)
            cols.append((raw(hi) - raw(lo)) / np.linalg.norm(hi - lo))
        return np.stack(cols, 1)

    status = "fixed_steps"
    try:
        a = np.zeros(30)
        m = M.copy()
        p = v.copy()
        if method == "trf":

            def residual(u):
                return np.r_[evaluate(u, M) - y, L @ u]

            def derivative(u):
                # central probes must stay feasible
                return np.vstack([jac(u), L])

            result = least_squares(
                residual,
                a,
                jac=derivative,
                bounds=(-0.15, 0.15),
                method="trf",
                max_nfev=8,
            )
            status = "trf_" + str(result.status)
        elif method in ["gcv", "discrepancy", "tsvd"]:
            U, s, V = np.linalg.svd(M, full_matrices=False)
            if method == "tsvd":
                u = V[:15].T @ ((U[:, :15].T @ (y - v)) / np.maximum(s[:15], 1e-12))
                u = u / max(1, np.max(abs(u)) / 0.15)
            else:
                trial = []
                for lam in 10.0 ** np.arange(-6, 7):
                    q = scale * lam
                    u = solve(M, y - v, q * np.eye(30), True)
                    mse = np.mean((v + M @ u - y) ** 2)
                    criterion = (
                        mse / (1 - np.sum(s * s / (s * s + q)) / len(y)) ** 2
                        if method == "gcv"
                        else abs(mse - scale * sd**2 / len(y))
                    )
                    trial.append((criterion, u))
                u = min(trial, key=lambda r: r[0])[1]
            Q = np.zeros_like(Q)
            evaluate(u, M)
        else:
            for j in range(4):
                if j and method in ["gn", "damped"]:
                    m = jac(a)
                penalty_j = (
                    scale * alpha * penalty(m, "smooth") if method == "updated" else Q
                )
                u = solve(m, y - p + m @ a, penalty_j)
                if method == "damped":
                    u = (u + a) / 2
                if method == "matched":
                    norm = np.linalg.norm(u)
                    if norm > 0 and np.max(abs(u)) * target / norm <= 0.15:
                        u *= target / norm
                    else:
                        status = "unmatched"
                r = evaluate(u, m)
                step = u - a
                if step @ step > 1e-20:
                    m += np.outer(r - p - m @ step, step) / (step @ step)
                a, p = u, r
    except Budget:
        status = "budget"
    return ticks, calls, status


def main():
    from physical import Cell, steps

    c = Cell()
    c.sim.steps = 20
    x = steps([0.55, 1.1, 0.275, 0.825, 1.375])
    z = np.load("phase15/cache/jac/30-0-default-0.025-0.001.npz")
    M = z["J"][:, :2].reshape(30, -1).T
    V = np.linalg.svd(M, full_matrices=False)[2][15:]
    v = z["y"][:2].flatten()
    with open(P / "development4.csv") as f:
        settings = {
            (int(r["noise"]), r["method"]): float(r["lam"]) for r in csv.DictReader(f)
        }
    for i in range(4):

        def sim(u, X):
            guard()
            return c.solve(0.5 + u / 0.3, X)

        truth = np.random.default_rng(17071000 + i).uniform(-0.15, 0.15, 30)
        t = sim(truth, x)
        for noise in [0, 1]:
            y = t[:2].flatten() + noise * np.random.default_rng(17072000 + i).normal(
                size=256
            )
            for method in [
                "iso",
                "weak",
                "smooth",
                "updated",
                "matched",
                "gcv",
                "discrepancy",
                "tsvd",
                "gn",
                "damped",
                "trf",
            ]:
                f = C / f"traj-{i}-{noise}-{method}.csv"
                if not f.exists():
                    kind = (
                        method
                        if method in ["weak", "smooth"]
                        else ("smooth" if method == "updated" else "iso")
                    )
                    ticks, total, status = optimize(
                        method,
                        M,
                        v,
                        y,
                        lambda u: sim(u, x[:2]).flatten(),
                        len(y) * max(0.1, noise) ** 2 / sd**2,
                        settings.get((noise, kind), 1.0),
                        target if method == "matched" else None,
                    )
                    best = np.inf
                    for r in ticks:
                        u = r.pop("u")
                        e = u - truth
                        w = np.linalg.norm(V @ e) ** 2
                        r.update(
                            i=i,
                            noise=noise,
                            method=method,
                            status=status,
                            total=total,
                            score_calls=3,
                            incumbent=int(r["loss"] < best),
                            estimate=" ".join(map(str, u)),
                            bounds=np.mean(abs(u) >= 0.1499999),
                            move=np.linalg.norm(u),
                            mae=np.mean(abs(e)),
                            prmse=np.sqrt(e @ e / 30),
                            weak=w,
                            strong=e @ e - w,
                            **metrics(t[2:], sim(u, x[2:]), 0.5, True),
                        )
                        best = min(best, r["loss"])
                    write(f, ticks)
                if method == "smooth":
                    with f.open() as src:
                        target = float(
                            min(csv.DictReader(src), key=lambda r: float(r["loss"]))[
                                "move"
                            ]
                        )
            print(i, noise, flush=True)


if __name__ == "__main__":
    main()
