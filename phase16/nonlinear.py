from design import *
from scipy.optimize import least_squares
import ctypes as ct, subprocess

subprocess.run(
    ["g++", "-O3", "-shared", "-fPIC", "phase16/hh.cpp", "-o", "phase16/cache/hh.so"],
    check=True,
)
fn = ct.CDLL(str(C / "hh.so")).run
fn.argtypes = [np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")] * 3 + [
    ct.c_int
]
fn.restype = None
x = drives("hh")


def sim(p, ids):
    global calls
    calls += len(ids)
    y = np.empty((len(ids), 128))
    fn(np.ascontiguousarray(p), x[ids], y, len(ids))
    return y


rows = []
for i in range(192, 208):
    guard()
    f = C / f"nonlinear{i}.csv"
    if f.exists():
        with f.open() as g:
            rows.extend(csv.DictReader(g))
        continue
    z = dict(np.load(C / f"hh-{i}.npz"))
    a, b = params("hh", i)
    obs = observations("hh", i, z)
    B, V = basis(z["F"])
    calls = 0
    np.testing.assert_allclose(sim(b, list(range(130))), z["truth"], atol=1e-5, rtol=0)
    sub = []
    with (C / f"choices-hh-{i}.csv").open() as g:
        picks = {
            r["method"]: list(map(int, r["ids"].split()))
            for r in csv.DictReader(g)
            if r["count"] == "1" and r["k"] == "32"
        }
    for arm in ["fixed", "projected", "schur", "learned"]:
        ids = picks[arm]
        J = z["J"][ids].reshape(-1, 3)
        r = (obs[ids] - z["y"][ids]).flatten()
        for method in [
            "center",
            "ridge",
            "bounded",
            "strong",
            "damped",
            "relinear",
            "lm",
            "trf",
        ]:
            calls = 0
            start = time.perf_counter()
            success = True

            def residual(p):
                return np.r_[(sim(p, ids) - obs[ids]).flatten(), 40 * (p - a)]

            p = a.copy()
            if method in ("ridge", "bounded", "strong"):
                if method == "bounded":
                    p = list(solve("hh", i, z, ids, obs, V))[1][1]
                else:
                    p += np.linalg.solve(
                        J.T @ J + (6400 if method == "strong" else 1600) * np.eye(3),
                        J.T @ r,
                    )
            elif method in ("lm", "trf"):
                fit = least_squares(
                    residual,
                    p,
                    method=method,
                    bounds=(0, 1) if method == "trf" else (-np.inf, np.inf),
                    max_nfev=12,
                )
                p = fit.x
                success = fit.success
            elif method != "center":
                for _ in range(4):
                    G = np.stack(
                        [
                            (residual(p + e) - residual(p - e)) / 0.002
                            for e in 0.001 * np.eye(3)
                        ],
                        1,
                    )
                    p = np.clip(
                        p
                        - np.linalg.lstsq(G, residual(p), rcond=None)[0]
                        * (0.5 if method == "damped" else 1),
                        0,
                        1,
                    )
            e = p - b
            row = dict(
                i=i,
                arm=arm,
                method=method,
                choice=ids[1],
                mae=abs(e).mean(),
                parameter_rmse=np.sqrt(e @ e / 3),
                weak=np.linalg.norm(e @ V),
                outside=int(np.any((p < 0) | (p > 1))),
                calls=calls,
                seconds=time.perf_counter() - start,
                success=success,
            )
            sub.append(dict(**row, **metrics(z["truth"][-1:], sim(p, [-1]), 0.5, True)))
    write(f, sub)
    rows.extend(sub)
write(P / "nonlinear.csv", rows)
