from neural import *

budgets = [1, 2, 3, 4, 6, 8]


def fixedpick(a, sel, quantile):
    avail = sorted(set(range(len(a) - 2)) - set(sel), key=lambda i: (a[i], i))
    return avail[round(quantile * (len(avail) - 1))]


def fixed():
    training = list(cells("phase15"))
    schedule = []
    ledger = []
    history = [[0] for _ in training]
    for h in range(1, 9):
        trials = {}
        for x in np.linspace(0, 1, 5):
            loss = []
            for (r, z), ids in zip(training, history):
                a, y = z["a"], z["y"]
                if len(a) - 3 < h:
                    continue
                sel = ids + [fixedpick(a, ids, x)]
                g = rc(a[sel], y[sel], 128, 128)[0]
                loss.append(
                    np.mean(
                        [
                            stats(y[j, :128], g * a[j] + y[j, :15].mean())["rmse"]
                            for j in [-2, -1]
                        ]
                    )
                )
            if not loss:
                raise RuntimeError("no train donors for this budget")
            trials[x] = np.mean(loss)
            ledger.append(dict(step=h, q=x, rmse=trials[x], n=len(loss)))
        win = min(trials, key=trials.get)
        schedule.append(win)
        for (r, z), ids in zip(training, history):
            if len(z["a"]) - 3 >= h:
                ids.append(fixedpick(z["a"], ids, win))
    write(P / "acquisition_train.csv", ledger)
    return schedule


@t.no_grad()
def member(a, y, query, b):
    x = t.Tensor(np.stack([features(a, y, q, v)[0] for q, v in zip(query, b)]))
    return np.stack([m(x).numpy() * 20 + b[:, None] for m in nets])


def choose(policy, all_a, ids, y, schedule, rng):
    a = all_a[ids]
    avail = np.array([i for i in range(len(all_a) - 2) if i not in ids])
    q = all_a[avail]
    if policy == "random":
        return rng.choice(avail)
    if policy == "fixed":
        return fixedpick(all_a, ids, schedule[len(ids) - 1])
    if policy == "diversity":
        u = abs(q[:, None] - a).min(1)
    if policy == "energy":
        u = q * q
    if policy == "spread":
        fits = np.array([rc(a, y, 128, 128, tau)[0] for tau in [5, 10, 15, 20, 30, 50]])
        err = np.mean(
            (fits[:, None, :] * a[None, :, None] + baseline(y)[None, :, None] - y) ** 2,
            axis=(1, 2),
        )
        w = np.exp(-0.5 * (err - err.min()) / max(1, err.min()))
        w /= w.sum()
        var = np.mean(w @ fits**2 - (w @ fits) ** 2)
        u = q**2 * max(0, var)
    if policy in ["D", "weak"]:
        _, tau, R = rc(a, y, 128, 128)
        J = np.stack(
            [
                drive(128, tau),
                R * (drive(128, tau + 0.001) - drive(128, tau - 0.001)) / 0.002,
            ],
            1,
        )
        # Unrounded utility is monotone in the added squared amplitude.
        F = (J.T @ J)[None] * (np.dot(a, a) + q * q)[:, None, None] + np.eye(2) * 1e-6
        u = np.linalg.slogdet(F)[1] if policy == "D" else np.linalg.eigvalsh(F)[:, 0]
    if policy == "neural":
        u = member(a, y, q, np.full(len(q), baseline(y).mean())).std(0).mean(1)
    if policy == "bisect":
        active = np.array([len(spikes(v)) > 0 for v in y])
        u = (
            q
            if not active.any()
            else -q
            if active.all()
            else -abs(q - 0.5 * (a[active].min() + a[~active].max()))
        )
    return avail[np.argmax(u)]


def run():
    global nets
    nets = []
    for s in seeds:
        m = Net("gated")
        m.load_state_dict(t.load(C / f"gated-{s}.pt", weights_only=True)["net"])
        nets.append(m.eval())
    schedule = fixed()
    allrows = []
    for r, z in cells():
        d = r["donor"]
        dest = C / f"acq{d}.csv"
        if not dest.exists():
            rows = []
            a, y = z["a"], z["y"][:, :128]
            for policy in [
                "fixed",
                "diversity",
                "energy",
                "spread",
                "D",
                "weak",
                "neural",
                "bisect",
                "random",
            ]:
                for seed in range(1801, 1817) if policy == "random" else [0]:
                    rng = np.random.default_rng(seed)
                    ids = [0]
                    for h in range(1, min(8, len(a) - 3) + 1):
                        chosen = choose(policy, a, ids, y[ids], schedule, rng)
                        assert chosen not in ids and 0 <= chosen < len(a) - 2
                        ids.append(chosen)
                        if h not in budgets:
                            continue
                        b = baseline(y[-2:])
                        pred = {
                            "rc": a[-2:, None] * rc(a[ids], y[ids], 128, 128)[0]
                            + b[:, None]
                        }
                        if h == 2:
                            pred["gated"] = member(a[ids], y[ids], a[-2:], b).mean(0)
                        for name, p in pred.items():
                            for j in [-2, -1]:
                                rows.append(
                                    dict(
                                        donor=d,
                                        sweep=r["order"][j],
                                        model=name,
                                        policy=policy,
                                        seed=seed,
                                        extra=h,
                                        selected=" ".join(r["order"][i] for i in ids),
                                        **stats(y[j], p[j]),
                                    )
                                )
            write(dest, rows)
        allrows.append(pd.read_csv(dest))
    g = pd.concat(allrows)
    g.to_csv(P / "acquisition.csv", index=False)
    out = []
    for (h, m), a in g.groupby(["extra", "model"]):
        donor = a.groupby(["policy", "donor"])[
            ["rmse", "rel", "f0.5", "f1", "f2", "f5"]
        ].mean()
        tab = donor.rmse.unstack(0)
        for k in tab:
            row = dict(
                extra=h, model=m, policy=k, n=len(tab), **donor.loc[k].mean().to_dict()
            )
            for ref in ["random", "fixed"]:
                delta = (tab[k] - tab[ref]).values
                lo, hi = np.quantile(
                    np.random.default_rng(18001)
                    .choice(delta, (10000, len(tab)))
                    .mean(1),
                    [0.025, 0.975],
                )
                row.update(
                    {ref + "_diff": delta.mean(), ref + "_lo": lo, ref + "_hi": hi}
                )
            out.append(row)
    write(P / "acquisition_summary.csv", out)


if __name__ == "__main__":
    run()
