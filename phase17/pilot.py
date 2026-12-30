import sys, time, resource
import numpy as np
from scipy.optimize import lsq_linear

sys.path[:0] = ["phase16", "phase14/fitting"]
from library import guard, Path
from metrics import write, metrics

P = Path("phase17")
C = P / "cache"
sd = 0.15 / np.sqrt(3)


def penalty(M, kind):
    s, V = np.linalg.svd(M, full_matrices=False)[1:]
    weights = {
        "iso": np.ones(len(s)),
        "weak": np.where(np.arange(len(s)) >= len(s) // 2, 100, 1),
        "smooth": 100 / (1 + 99 * (s / s[0]) ** 2),
    }
    return V.T @ (weights[kind][:, None] * V)


def solve(M, y, Q, clip=False):
    A = np.vstack([M, np.linalg.cholesky(Q).T])
    b = np.r_[y, np.zeros(M.shape[1])]
    if clip:
        return np.clip(np.linalg.lstsq(A, b, rcond=None)[0], -0.15, 0.15)
    z = lsq_linear(A, b, bounds=(-0.15, 0.15), method="bvls", max_iter=1000)
    if not z.success:
        print("BVLS fallback", z.message, flush=True)
        z = lsq_linear(
            A, b, bounds=(-0.15, 0.15), method="trf", max_iter=1000, tol=1e-10
        )
    if not z.success:
        raise ArithmeticError(z.message)
    return z.x


def path(M, v, y, Q, simulate, clip, limit):
    m = M.copy()
    a = np.zeros(len(Q))
    out = []
    for j in range(limit):
        u = solve(m, y - v + m @ a, Q, clip)
        fitted = simulate(u)
        loss = np.sum((fitted - y) ** 2) + u @ Q @ u
        out.append(
            (
                u,
                loss,
                np.sqrt(np.mean((fitted - y) ** 2)),
                np.linalg.norm(u - a),
                np.linalg.norm(m.T @ (fitted - y) + Q @ u),
            )
        )
        step = u - a
        if step @ step > 1e-20:
            m += np.outer(fitted - v - m @ step, step) / (step @ step)
        a, v = u, fitted
    return out


def main(start, end, stride):
    from physical import Cell, steps

    c = Cell()
    c.sim.steps = 20
    x = steps([0.55, 1.1, 0.275, 0.825, 1.375])
    z = np.load("phase15/cache/jac/30-0-default-0.025-0.001.npz")
    M = z["J"][:, :2].reshape(30, -1).T
    V = np.linalg.svd(M, full_matrices=False)[2][15:]
    v = z["y"][:2].flatten()
    np.testing.assert_allclose(c.solve(np.full(30, 0.5), x), z["y"], atol=1e-5, rtol=0)
    for i in range(start, end, stride):
        t = time.monotonic()
        rows = []
        f = C / f"pilot-{i}.csv"
        if f.exists():
            continue

        def sim(u, X):
            guard()
            assert np.max(abs(u)) <= 0.15000001
            return c.solve(0.5 + u / 0.3, X)

        truth = np.random.default_rng(17071000 + i).uniform(-0.15, 0.15, 30)
        targets = sim(truth, x)
        eps = np.random.default_rng(17072000 + i).normal(size=256)
        for noise in [0, 1]:
            y = targets[:2].flatten() + noise * eps

            def record(
                method, lam, j, u, loss, train, step, grad, calls, cpu, wall, selected
            ):
                p = sim(u, x[2:])
                e = u - truth
                w = np.linalg.norm(V @ e) ** 2
                rows.append(
                    dict(
                        i=i,
                        noise=noise,
                        method=method,
                        lam=lam,
                        stage=j,
                        selected=selected,
                        mae=np.mean(abs(e)),
                        param_rmse=np.sqrt(e @ e / 30),
                        weak=w,
                        strong=e @ e - w,
                        move=np.linalg.norm(u),
                        bounds=np.mean(abs(u) >= 0.1499999),
                        loss=loss,
                        training=train,
                        step=step,
                        gradient=grad,
                        fit_calls=calls,
                        score_calls=3,
                        cpu=cpu,
                        wall=wall,
                        estimate=" ".join(map(str, u)),
                        **metrics(targets[2:], p, 0.5, True),
                    )
                )

            record(
                "center",
                0,
                0,
                np.zeros(30),
                np.sum((v - y) ** 2),
                np.sqrt(np.mean((v - y) ** 2)),
                0,
                0,
                0,
                0,
                0,
                1,
            )
            for method in ["legacy", "bounded", "iso", "weak", "smooth", "map"]:
                for lam in (
                    10.0 ** np.arange(-6, 7)
                    if method in ["iso", "weak", "smooth"]
                    else [1.0]
                ):
                    timer = time.process_time()
                    wall = time.monotonic()
                    Q = np.eye(30)
                    if method == "map":
                        Q *= max(0.1, noise) ** 2 / sd**2
                    if method in ["iso", "weak", "smooth"]:
                        Q = (
                            penalty(M, method)
                            * lam
                            * len(y)
                            * max(0.1, noise) ** 2
                            / sd**2
                        )
                    ticks = []

                    def run(u):
                        a = sim(u, x[:2]).flatten()
                        ticks.append(
                            (time.process_time() - timer, time.monotonic() - wall)
                        )
                        return a

                    trace = path(
                        M,
                        v,
                        y,
                        Q,
                        run,
                        method == "legacy",
                        4 if method in ["legacy", "bounded"] else 1,
                    )
                    best = np.argmin([a[1] for a in trace])
                    for j, r in enumerate(trace):
                        record(
                            method,
                            lam,
                            j + 1,
                            *r,
                            2 * (j + 1),
                            *ticks[j],
                            int(j == best),
                        )
        write(f, rows)
        print(
            i,
            len(rows),
            time.monotonic() - t,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )


if __name__ == "__main__":
    args = list(map(int, sys.argv[1:]))
    del sys.argv[1:]
    main(*args)
