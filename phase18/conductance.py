from hh import *


def prepare():
    rng = np.random.default_rng(1803)
    X = []
    Y = []
    for r, z in cells("phase15"):
        d = r["donor"]
        a, y = z["a"], z["y"]
        path = C / f"conduct{d}.npz"
        draws = [rng.choice(len(a), 4, replace=False) for _ in range(96)]
        if not path.exists():
            pairs = []
            ys = []
            mem = {}
            for ids in draws:
                i = ids[:3]
                j = ids[3]
                b = y[j, :15].mean()
                x, _ = features(a[i], y[i], a[j], b)
                key = tuple(sorted(i))
                if key not in mem:
                    mem[key] = fit_hh(a[i], y[i], a, np.zeros(len(a)), False)[0]["hh"]
                x[:, 3] = mem[key][j] / 20
                pairs.append(x)
                ys.append((y[j, :128] - b) / 20)
            save(path, x=pairs, y=ys)
        with np.load(path) as f:
            X.extend(f["x"])
            Y.extend(f["y"])
    return t.Tensor(np.stack(X)), t.Tensor(np.stack(Y))


def run():
    x, y = prepare()
    nets = []
    for seed in seeds:
        guard()
        t.manual_seed(seed)
        model = Net("gated")
        opt = t.optim.Adam(model.parameters(), lr=0.003)
        path = C / f"conduct{seed}.pt"
        if not path.exists():
            for i in np.random.default_rng(seed).integers(0, len(x), (300, 24)):
                opt.zero_grad()
                loss = (model(x[i]) - y[i]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
                opt.step()
            tmp = path.with_suffix(".tmp")
            t.save(model.state_dict(), tmp)
            tmp.replace(path)
        model.load_state_dict(t.load(path, weights_only=True))
        nets.append(model.eval())
    rows = []
    for r, z in cells():
        a, y = z["a"], z["y"]
        d = r["donor"]
        base = np.load(C / f"hh{d}.npz")["hh"]
        for j in [-2, -1]:
            b = y[j, :15].mean()
            x, _ = features(a[:3], y[:3], a[j], b)
            x[:, 3] = (base[j] - b) / 20
            with t.no_grad():
                p = np.stack(
                    [net(t.Tensor(x)[None])[0].numpy() * 20 + b for net in nets]
                )
            for m, v in zip(
                ["hh" + str(s) for s in seeds] + ["hh_gated"], [*p, p.mean(0)]
            ):
                rows.append(
                    dict(
                        model=m,
                        donor=d,
                        sweep=r["order"][j],
                        fit=64,
                        end=64,
                        section="within",
                        **stats(y[j, :128], v),
                    )
                )
    write(P / "conduct_scores.csv", rows)
    summarize(
        pd.DataFrame(rows),
        pd.read_csv(P / "passive_scores.csv").query("model=='fitted'"),
        "conduct",
    )


if __name__ == "__main__":
    run()
