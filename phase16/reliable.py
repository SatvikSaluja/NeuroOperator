from design import *


def quantile(x):
    return np.sort(x, axis=0)[min(len(x), int(np.ceil(0.9 * (len(x) + 1)))) - 1]


def run(n):
    W, Y, J = setup(n)
    dataset = []
    threshold = np.median([params(n, i)[0][0] for i in range(64)])
    for i in range(64, 384):
        guard()
        z = dict(np.load(C / f"{n}-{i}.npz"))
        y, g = predict(i, W, Y, J)
        B, V = basis(z["F"])
        G = info(n, g)
        group = int(params(n, i)[0][0] > threshold)
        m = y.mean(0)
        j = g.mean(0)
        err = [
            abs(m - z["y"][1:129]).max(1),
            np.linalg.norm(j - z["J"][1:129], axis=(1, 2)),
        ]
        spread = [y.std(0).max(1), np.linalg.norm(g.std(0), axis=(1, 2))]
        utilities = []
        for fun in [gain, schur]:
            u = fun(B, V, G)
            truth = fun(B, V, z["F"][1:129])
            utilities.append((u.mean(0), truth))
            err.append(abs(truth - u.mean(0)))
            spread.append(u.std(0))
        dataset.append((group, np.array(err), np.array(spread) + 1e-6, utilities))
    rows = []
    checks = []
    for mode in ["flat", "scaled", "local"]:
        for group in [0, 1]:
            q = quantile(
                [
                    np.max(e / (s if mode != "flat" else 1), 1)
                    for g, e, s, u in dataset[:128]
                    if mode != "local" or g == group
                ]
            )
            for i, (g, e, s, u) in enumerate(dataset[128:], 192):
                if g != group:
                    continue
                radius = q[:, None] * (s if mode != "flat" else np.ones_like(s))
                common = dict(
                    system=n,
                    i=i,
                    split="id" if i < 320 else "shift",
                    group=g,
                    mode=mode,
                )
                for j, target in enumerate(["wave", "jac", "projected", "schur"]):
                    rows.append(
                        dict(
                            **common,
                            target=target,
                            covered=int(np.all(e[j] <= radius[j])),
                            width=2 * radius[j].mean(),
                            spread=s[j].mean(),
                            error=e[j].max(),
                        )
                    )
                for j, (m, t) in enumerate(u, 2):
                    upper = m + radius[j]
                    for policy, index in [
                        ("upper", np.argsort(-upper)),
                        ("mean",np.argsort(-m)),
                        ("random", np.random.default_rng(i + 161).permutation(128)),
                    ]:
                        best = -np.inf
                        for step in range(1, 9):
                            best = max(best, t[index[step - 1]])
                            cert = max(0, upper[index[step:]].max() - best)
                            for budget in [1, 2, 4, 8]:
                                if step == budget or (step < budget and cert == 0):
                                    loss = t.max() - best
                                    checks.append(
                                        dict(
                                            **common,
                                            score=j,
                                            policy=policy,
                                            budget=budget,
                                            used=step,
                                            calls=step * 2 * dims[n],
                                            early=int(step < budget),
                                            regret=loss,
                                            certificate=cert,
                                            violation=int(loss > cert + 1e-9),
                                            regret_per_call=loss / (step * 2 * dims[n]),
                                        )
                                    )
                            if cert == 0:
                                break
    write(C / f"coverage-{n}.csv", rows)
    write(C / f"verify-{n}.csv", checks)
    import pandas as pd

    for tag, r, labels in [
        ("coverage", rows, ["target"]),
        ("verify", checks, ["score", "policy", "budget"]),
    ]:
        df = pd.DataFrame(r)
        df.groupby(["system", "split", "group", "mode"] + labels).mean(
            numeric_only=True
        ).drop(columns="i").to_csv(P / f"{tag}-{n}.csv")
        if tag == "coverage":
            select = []
            for (sp, target), a in df[df["mode"] == "scaled"].groupby(
                ["split", "target"]
            ):
                for frac in [0.25, 0.5, 0.75, 1]:
                    b = a.nsmallest(round(len(a) * frac), "spread")
                    select.append(
                        dict(
                            system=n,
                            split=sp,
                            target=target,
                            retain=frac,
                            error=b.error.mean(),
                            covered=b.covered.mean(),
                        )
                    )
            write(P / f"risk-{n}.csv", select)


if __name__ == "__main__":
    run(sys.argv[1])
