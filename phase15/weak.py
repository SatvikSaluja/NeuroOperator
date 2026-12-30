"""Offline analysis. Only publish complete profile groups. Run with BLAS=1."""

from metrics import *
import itertools, json

R = P / "weak"
R.mkdir(exist_ok=True)


def file(d, i, loc, dt, h):
    return C / "jac" / f"{d}-{i}-{loc}-{dt}-{h}.npz"


def load(d, i, loc, dt, h):
    with np.load(file(d, i, loc, dt, h)) as z:
        return dict(z)


def summarize(d, dt, h, loc, fresh):
    target = R / f"{d}-{loc}-{dt}-{h}-{int(fresh)}.csv"
    if target.exists():
        return
    guard()
    ids = range(32, 48) if fresh else range(32)
    indices = [0, 1] if loc == "default" else ids
    if not all(file(d, i, loc, dt, h).exists() for i in indices):
        return
    if (
        fresh
        and not all(file(d, i, "truth", dt, h).exists() for i in [*ids, 0])
        or fresh
        and not file(d, 0, "default", dt, h).exists()
    ):
        return
    A = [load(d, i, loc, dt, h) for i in indices]
    if loc == "default":
        np.testing.assert_allclose(A[0]["J"], A[1]["J"], atol=1e-7, rtol=1e-8)
        if A[0]["ranges"].size:
            write(
                R / f"ranges{d}.csv",
                [
                    dict(
                        index=j,
                        max_mv=np.max(abs(v)),
                        inactive=int(np.max(abs(v)) < 1e-5),
                    )
                    for j, v in enumerate(A[0]["ranges"])
                ],
            )
        A = [A[0]] * len(ids)
    J = np.array([z["J"] for z in A])
    a = np.array([z["a"] for z in A])
    profiles = [dict(np.load(C / "input" / f"{d}-{i}.npz")) for i in ids]
    truth = np.array([z["truth"] for z in profiles])
    if fresh:
        z = load(d, 0, "default", dt, h)
        M = z["J"][:, :2].reshape(d, -1)
        B = np.linalg.solve(M @ M.T + np.eye(d), M)
        Y = np.stack(
            [load(d, i, "truth", dt, h)["y"][:2] - z["y"][:2] for i in ids]
        ).reshape(len(ids), -1)
        noise = np.random.default_rng(151).normal(size=Y.shape)
        methods = {
            f"ridge{n}": np.clip(0.5 + (Y + n * noise) @ B.T / 0.3, 0, 1)
            for n in [0, 1]
        }
    else:
        methods = {
            k: np.stack([z[k] for z in profiles])
            for k in (
                ["cma", "abc", "hybrid"] if loc in ("truth", "default") else [loc]
            )
        }
    rows = []
    for scale, w in [
        ("gain", np.ones(d)),
        ("unit", np.full(d, 1 / 0.3)),
        ("relative", 1 / (0.85 + 0.3 * a)),
        ("physical", A[0]["scale"]),
    ]:
        w = np.broadcast_to(w, a.shape)
        for protocol, Q in [("fit", J[:, :, :2]), ("independent", J[:, :, 2:])]:
            V = np.divide(
                Q.reshape(len(ids), d, -1),
                w[:, :, None],
                out=np.zeros((len(ids), d, Q.shape[2] * 128)),
                where=w[:, :, None] != 0,
            )
            _, s, U = np.linalg.svd(V.transpose(0, 2, 1), full_matrices=False)
            U = U[:, ::-1, :]
            for method, est in methods.items():
                err = (est - truth) * 0.3 * w

                def energy(e):
                    return np.cumsum(((U @ e[..., None])[..., 0]) ** 2, axis=-1)

                num = energy(err)
                rng = np.random.default_rng(151)
                W = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 5000)
                boot = W @ num
                lo, hi = np.quantile(boot / boot[:, [-1]], [0.025, 0.975], axis=0)
                perm = energy(
                    rng.permuted(np.broadcast_to(err, (128, *err.shape)), axis=-1)
                ).sum((0, 1))
                gauss = energy(
                    rng.normal(size=(128, *err.shape)) * np.sqrt(np.mean(err**2, 0))
                ).sum((0, 1))
                for k in range(1, d + 1):
                    j = k - 1
                    gap = (
                        s[:, -k - 1] - s[:, -k] if k < d else np.full(len(ids), np.inf)
                    )
                    rows.append(
                        dict(
                            d=d,
                            loc=loc,
                            dt=dt,
                            h=h,
                            n=len(ids),
                            method=method,
                            scale=scale,
                            protocol=protocol,
                            k=k,
                            fraction=num[:, j].sum() / num[:, -1].sum(),
                            lo=lo[j],
                            hi=hi[j],
                            isotropic=k / d,
                            permuted=perm[j] / perm[-1],
                            matched=gauss[j] / gauss[-1],
                            ties=int((gap <= 1e-10 * s[:, 0]).sum()),
                        )
                    )
    write(target, rows)
    print(target, len(rows), flush=True)


if __name__ == "__main__":
    for d, dt, h, loc in itertools.product(
        [20, 10, 30],
        [0.025, 0.0125],
        [0.001, 0.0001],
        ["truth", "default", "hybrid", "cma", "abc"],
    ):
        summarize(d, dt, h, loc, False)
        if loc in ("truth", "default"):
            summarize(d, dt, h, loc, True)
