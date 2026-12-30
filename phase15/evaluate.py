"""Offline acquisition replay. Numerical scores enter only the oracle, verification and scoring."""

from policy import *
from metrics import *
from scipy.stats import rankdata
from functools import lru_cache


def ld(A):
    return np.linalg.slogdet(A)[1]


def utility(base, J, V):
    H = V.T @ base @ V
    Z = J @ V
    return ld(H + Z.swapaxes(-2, -1) @ Z) - ld(H)


def verify(score, upper, truth):
    best = -np.inf
    winner = None
    order = np.argsort(-upper, kind="stable")
    count = 0
    for j in order[:2]:
        if upper[j] <= best:
            break
        value = truth[j]
        count += 1
        if value > best:
            winner = j
            best = value
    bound = max(0.0, float(upper[order[count]] - best))
    return winner, count, bound


def rank(x, y):
    a, b = rankdata(x), rankdata(y)
    return np.corrcoef(a, b)[0, 1] if a.std() * b.std() else np.nan


def loadnp(f):
    with np.load(f) as z:
        return dict(z)


@lru_cache(maxsize=4)
def policies(sysname):
    if not all(
        (C / f"{sysname}-{mode}-{s}.policy").exists()
        for mode in ["contrast", "joint"]
        for s in seeds
    ):
        raise RuntimeError("Pending policy checkpoints")
    return {
        mode: [fitpolicy(sysname, mode, s) for s in seeds]
        for mode in ["contrast", "joint"]
    }


def recovery(a, truth, J, y, obs, sigma, k, mode, i):
    rng = np.random.default_rng(156000 + i)
    mask = np.ones(y.shape[1], bool)
    if mode == "missing":
        mask[::2] = False
    s = sigma * (2 if mode == "double" else 1)
    measured = obs + sigma * (mode == "offset") + s * rng.normal(size=obs.shape)
    # Same draw on each candidate across arms, independent draw for repeat.
    B = J[[0, k]][:, mask].reshape(-1, len(a)) / s
    r = measured[[0, k]][:, mask] - y[[0, k]][:, mask]
    if k == 0:
        r[1] = (
            obs[0] - y[0] + sigma * (mode == "offset") + s * rng.normal(size=y.shape[1])
        )[mask]
    mat = B.T @ B + 1600 * np.eye(len(a))
    delta = np.linalg.solve(mat, B.T @ r.ravel() / s)
    initial = B[: mask.sum()]
    prior = np.linalg.solve(
        initial.T @ initial + 1600 * np.eye(len(a)), initial.T @ r[0] / s
    )
    return (
        np.mean(abs(a + delta - truth)),
        np.mean(abs(a + prior - truth)),
        np.sqrt(np.diag(np.linalg.inv(mat))).mean(),
    )


def evaluate(system, name):
    d = dims[system]
    sigma = noise(system)
    res = []
    dec = []
    cal = []
    for i, dt, H in cases():
        guard()
        study = (
            ("dt" + str(dt) if dt != 0.5 else "H" + str(H))
            if (dt, H) != (0.5, 64)
            else ("cal" if i < 1000 else "id" if i < 2000 else "shift")
        )
        a, truth = anchor(i, d)
        key = dict(system=system, model=name, study=study, i=i)
        ref = loadnp(C / f"{system}-{i}-{dt}-{H}.npz")
        J = ref["J"]
        y = ref["y"]
        obs = ref["obs"]
        base = J[0].T @ J[0] / sigma**2 + 1600 * np.eye(d)
        V = np.linalg.eigh(base)[1][:, : d // 2]
        oracle = utility(base, J / sigma, V)
        target = oracle[1:]
        pred = [loadnp(C / f"pred-{system}-{name}-{s}-{i}-{dt}-{H}.npz") for s in seeds]
        Y = np.stack([r["y"] for r in pred])
        G = np.stack([r["J"] for r in pred])
        U = utility(base, G / sigma, V)
        score = U.mean(0)
        sd = U.std(0, ddof=1)
        raw = abs(score - target)
        gaps = np.array(
            [
                abs(Y.mean(0) - y[1:]).max(),
                np.linalg.norm(G.mean(0) - J[1:], axis=(1, 2)).max(),
                raw.max(),
                (raw / (sd + 1e-6)).max(),
            ]
        )
        if study == "cal":
            cal.append(gaps)
        if len(cal) == 16 and study == "cal":
            cutoff = np.sort(cal, axis=0)[int(np.ceil(0.9 * 17)) - 1]
        for j, s in enumerate(seeds + [0]):
            v, g, u = (Y[j], G[j], U[j]) if s else (Y.mean(0), G.mean(0), score)
            pick = u.argmax()
            loss = target.max() - target[pick]
            row = dict(
                **key,
                seed=s,
                **metrics(y[1:], v, dt, system in ["hh", "hnn"]),
                jac=np.linalg.norm(g - J[1:]) / max(np.linalg.norm(J[1:]), 1e-15),
                rho=rank(u, target),
                regret=loss,
                failure=int(loss > 0.1 * target.max()),
                optimum=target.max(),
                selected=pick + 1,
                inference_s=float(
                    pred[j]["seconds"] if s else sum(z["seconds"] for z in pred)
                ),
            )
            mae, initial, postsd = recovery(
                a, truth, J, y, obs, sigma, pick + 1, "base", i
            )
            res.append(dict(**row, mae=mae, initial=initial, postsd=postsd))
        if study == "cal":
            continue
        if name == "fno" and study in ["id", "shift"]:
            # Policy training is amortized. It sees only the noisy first experiment and supplied center.
            groups = policies(system)
            measured = obs + sigma * np.random.default_rng(156000 + i).normal(
                size=obs.shape
            )
            learned = {k: choose(v, a, measured[0]) for k, v in groups.items()}
        else:
            learned = {}
        bound = score + cutoff[3] * (sd + 1e-6)
        chosen, count, cert = verify(score, bound, target)
        risk = score - sd
        rng = np.random.default_rng(157000 + i)
        pair = rng.permutation(5)[:2]
        top = np.argsort(-(score + sd))[:2]
        direct = utility(base, G / sigma, np.eye(d)).mean(0)
        opts = {
            "predicted": (score.argmax() + 1, 0),
            "penalized": (risk.argmax() + 1, 0),
            "full_predicted": (direct.argmax() + 1, 0),
            "verified": (top[target[top].argmax()] + 1, 2),
            "calibrated": (chosen + 1, count),
            "disagree": (Y.std(0).mean(1).argmax() + 1, 0),
        }
        if name == "fno":
            allF = base + J[1:].transpose(0, 2, 1) @ J[1:] / sigma**2
            opts.update(
                random=(pair[0] + 1, 0),
                repeat=(0, 0),
                D=(ld(allF).argmax() + 1, 5),
                E=(np.linalg.eigvalsh(allF)[:, 0].argmax() + 1, 5),
                numerical=(target.argmax() + 1, 5),
                random_verify=(pair[target[pair].argmax()] + 1, 2),
            )
            opts.update({k: (v, 0) for k, v in learned.items()})
        for method, (k, n) in opts.items():
            for mode in (
                ["base", "double", "missing", "offset"]
                if study in ["id", "shift"] and method not in learned
                else ["base"]
            ):
                mae, initial, postsd = recovery(a, truth, J, y, obs, sigma, k, mode, i)
                regret = target.max() - oracle[k]
                postmae = np.nan
                if method == "joint":
                    postmae = np.mean(
                        abs(
                            infer(groups["joint"], a, measured[0], k, measured[k])
                            - truth
                        )
                    )
                dec.append(
                    dict(
                        **key,
                        method=method,
                        mode=mode,
                        choice=k,
                        regret=regret,
                        mae=mae,
                        initial=initial,
                        postsd=postsd,
                        posterior_net_mae=postmae,
                        failure=int(regret > 0.1 * target.max()),
                        verified=n,
                        calls=n * 2 * d,
                        certificate=cert if method == "calibrated" else np.nan,
                        violated=int(regret > cert + 1e-10)
                        if method == "calibrated"
                        else np.nan,
                    )
                )
        for j, label in enumerate(["wave", "sensitivity", "gain", "normalized"]):
            res[-1][label + "_max"] = gaps[j]
            res[-1][label + "_radius"] = cutoff[j]
            res[-1][label + "_covered"] = int(gaps[j] <= cutoff[j])
        res[-1]["spread"] = sd[score.argmax()]
        res[-1]["wave_spread"] = Y.std(0).max()
        res[-1]["jac_spread"] = np.linalg.norm(G.std(0), axis=(1, 2)).max()
    for r in res:
        for k in res[-1]:
            r.setdefault(k, np.nan)
    write(P / f"raw/{system}-{name}.csv", res)
    write(P / f"raw/{system}-{name}-choices.csv", dec)


if __name__ == "__main__":
    (P / "raw").mkdir(exist_ok=True)
    for name in models:
        evaluate(sys.argv[1], name)
