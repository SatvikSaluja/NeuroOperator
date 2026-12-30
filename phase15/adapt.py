"""One-action test-time refinement with fixed candidate surrogate slopes."""

from evaluate import *
from copy import deepcopy


def adapt(group, a, initial, J0, G, sd, i):
    H = J0.T @ J0 / sd**2 + np.eye(len(a)) * 1600
    A = tensor(G @ np.linalg.inv(np.linalg.cholesky(H).T) / sd)
    probs = []
    for seed, (m, z) in zip(seeds, group):
        t.manual_seed(158000 + i + seed)
        policy = deepcopy(m[0])
        x = t.cat([(tensor(initial) - z["mu"]) / z["sd"], tensor(a)])
        opt = t.optim.Adam(policy.parameters(), lr=0.003)
        for _ in range(10):
            # Conditional posterior mean cancels for additive linear Gaussian likelihood ratios.
            samples = t.randn(32, 1, len(a), 16)
            projected = A @ samples
            noisy = projected[:, :, :, :1] + t.randn(32, 5, A.shape[1], 1)
            logits = -0.5 * (projected - noisy).square().sum(2)
            utility = (logits[:, :, 0] - t.logsumexp(logits, 2)).mean(0)
            loss = -(policy(x).softmax(0) * utility).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        probs.append(policy(x).softmax(0).detach())
    return int(t.stack(probs).mean(0).argmax()) + 1


def experiment(name):
    rows = []
    diff = []
    group = policies(name)["contrast"]
    sd = noise(name)
    for i in [*range(1000, 1024), *range(2000, 2016)]:
        guard()
        study = "id" if i < 2000 else "shift"
        a, b = anchor(i, dims[name])
        z = loadnp(C / f"{name}-{i}-0.5-64.npz")
        J = z["J"]
        initial = z["obs"][0] + sd * np.random.default_rng(156000 + i).normal(size=128)
        G = np.mean(
            [loadnp(C / f"pred-{name}-fno-{s}-{i}-0.5-64.npz")["J"] for s in seeds], 0
        )
        before = time.perf_counter()
        k = choose(group, a, initial)
        mid = time.perf_counter()
        j = adapt(group, a, initial, J[0], G, sd, i)
        end = time.perf_counter()
        B = J[0].T @ J[0] / sd**2 + 1600 * np.eye(len(a))
        U = utility(B, J / sd, np.linalg.eigh(B)[1][:, : len(a) // 2])
        for action, method, cost in [
            (k, "frozen", mid - before),
            (j, "adapted", end - mid),
        ]:
            mae, *_ = recovery(a, b, J, z["y"], z["obs"], sd, action, "base", i)
            rows.append(
                dict(
                    system=name,
                    study=study,
                    i=i,
                    method=method,
                    choice=action,
                    policy_seconds=cost,
                    mae=mae,
                    regret=U[1:].max() - U[action],
                )
            )
    for study in ["id", "shift"]:
        for metric in ["mae", "regret"]:
            x = np.array([r[metric] for r in rows if r["study"] == study])
            delta = x[1::2] - x[::2]
            mean, lo, hi = ci(delta)
            diff.append(
                dict(
                    system=name,
                    study=study,
                    metric=metric,
                    adapted_minus_frozen=mean,
                    lo=lo,
                    hi=hi,
                )
            )
    write(P / f"adapt-{name}.csv", rows)
    write(P / f"adapt-{name}-diff.csv", diff)


if __name__ == "__main__":
    experiment(sys.argv[1])
