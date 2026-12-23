"""Forecast-based risk screening and upper bounds for mean per-cell ring RMSE."""

import feedback2 as fb
from base import cfg, guard, load, np, run, save
from feedback_train import checkpoint, model, torch
from scipy.stats import spearmanr

from evaluate import rmse, row, scores, write


@torch.no_grad()
def main():
    n = cfg["splits"]["ring"]
    cfg["splits"].update(cal=n, shift=n)
    g = np.array(cfg["coupling"])
    cases = {}
    baseline = load("ring")
    tr = load("pair")
    ids = set(map(tuple, baseline["p"].reshape(-1, 4))) | set(
        map(tuple, tr["p"].reshape(-1, 4))
    )
    boot = np.random.default_rng(77398).integers(n, size=(10000, n))
    for group in ["cal", "ring", "shift"]:
        d = load(group)
        if group == "cal":
            assert not ids & set(map(tuple, d["p"].reshape(-1, 4)))
        if group == "shift":
            for k in ["x", "p"]:
                np.testing.assert_array_equal(baseline[k], d[k])
        fb.D = 8 if group == "shift" else 4
        cfg["coupling"] = (g * (1.5 if group == "shift" else 1)).tolist()
        forecasts = []
        for seed in cfg["seeds"]:
            guard()
            name = "out" if group == "ring" else group
            f = run / f"models/{name}-matched1536-{seed}.npz"
            if not f.exists():
                assert group != "ring"
                ms = [model(j, "original", seed).double() for j in range(2)]
                for j, m in enumerate(ms):
                    m.load_state_dict(
                        torch.load(
                            checkpoint(j, "matched1536", seed), weights_only=True
                        )["weights"]
                    )
                audit = []
                a = np.concatenate(
                    [
                        fb.integrate(
                            ms, d["x"][i : i + 32], d["p"][i : i + 32], True, audit
                        )
                        for i in range(0, n, 32)
                    ]
                )
                save(f, lambda w: np.savez_compressed(w, online=a, audit=max(audit)))
            with np.load(f) as z:
                forecasts.append(z["online"])
        v = np.stack(forecasts)
        y = d["y"]
        pred = v.mean(0)
        spread = np.sqrt(v.var(0).mean((1, 2)))
        err = rmse(pred, y).mean(1)
        avg = rmse(v, y).mean((0, 2))
        assert err.shape == avg.shape == (n,)
        cases[group] = (err, spread)
        if group == "cal":
            continue

        def f1(a):
            return scores(a.reshape(-1, 128), y.reshape(-1, 128))["f1"]

        keep = np.argsort(spread)[: n // 2]
        order = spread[boot].argsort(1)[:, : n // 2]
        delta = np.take_along_axis(err[boot], order, axis=1).mean(1) - err[boot].mean(1)
        lo, hi = np.quantile(delta, [0.025, 0.975])
        row(
            "screen",
            group=group,
            individual=avg.mean(),
            ensemble=err.mean(),
            f1_individual=np.mean([f1(a) for a in v]),
            f1_ensemble=f1(pred),
            rho=spearmanr(err, spread).statistic,
            retained=err[keep].mean(),
            delta=err[keep].mean() - err.mean(),
            low=lo,
            high=hi,
        )
        r, s = cases["cal"]
        for method in ["constant", "scaled"]:
            u = 1 + spread if method == "scaled" else np.ones(n)
            cal = r / (1 + s) if method == "scaled" else r
            upper = u * np.sort(cal)[int(np.ceil(0.9 * (n + 1))) - 1]
            loss = np.maximum(0.9 * (err - upper), -0.1 * (err - upper))
            row(
                "coverage",
                group=group,
                method=method,
                n=n,
                covered=int(sum(err <= upper)),
                coverage=np.mean(err <= upper),
                mean_bound=upper.mean(),
                pinball=loss.mean(),
            )
            for i in range(n):
                row(
                    "risk",
                    group=group,
                    method=method,
                    case=i,
                    error=err[i],
                    spread=spread[i],
                    upper=upper[i],
                    loss=loss[i],
                )
    write()


if __name__ == "__main__":
    main()
