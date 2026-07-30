"""Post hoc attribution controls. No tuning on evaluation labels."""

import numpy as np
from assess import ci, effects, out, stats, table, traces
from fit import perturb
from scipy.linalg import solve
from sensitivity import compare, secant


def features(x, lags):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0, 0), (lags, lags))), 2 * lags + 1, axis=1
    )


def linear():
    # Same ±4 ms support as two 5-tap local filters, with no spectral tail.
    x = traces("lowfit", 256)
    y = traces("fit", 256)
    taps = []
    for j in range(2):
        X = features(x[:, j], 4).reshape(-1, 9)
        gram = X.T @ X
        taps.append(
            solve(
                gram + np.eye(9) * 1.0e-6 * np.trace(gram),
                X.T @ y[:, j].ravel(),
                assume_a="pos",
            )
        )
    np.savetxt(out / "taps.csv", np.array(taps), delimiter=",")

    def predict(z):
        return np.stack([features(z[:, j], 4) @ taps[j] for j in range(2)], 1)

    q, v = [predict(traces(tag)) for tag in ("lownew", "lowswap")]
    y, z = traces("new"), traces("swap")
    print("linear", stats(y, q))
    table("linear.csv", [stats(y, q)])
    table("linear_effects.csv", effects((y, z), {"linear": (q, v)}))
    t = perturb("lownew", 0, 24)
    d = secant(predict(t.reshape(-1, 2, 80)).reshape(t.shape), 0.04)
    table(
        "linear_sensitivity.csv",
        compare("linear", "fd.04", d, secant(perturb("new", 0, 24), 0.04)),
    )
    return q


def loss(q, y):
    return np.linalg.norm((q - y).sum(1), axis=1) / np.linalg.norm(y.sum(1), axis=1)


def main():
    q = linear()
    raw = np.load(out / "multifidelity.npz")
    y = raw["truth"]
    f = np.load(out / "forward.npz")
    rows = []
    for k, p in [
        ("graph", f["graph"][0]),
        ("H", f["H"][0]),
        ("linear", q),
        ("coarse", raw["coarse"]),
        ("direct", raw["direct"]),
        ("residual", raw["residual"]),
        ("constrained", raw["constrained"]),
    ]:
        e = loss(p, y)
        d = loss(raw["constrained"], y) - e
        lo, hi = ci(d)
        rows.append(
            {
                "name": k,
                "mean": e.mean(),
                "median": np.median(e),
                "under20": int((e < 0.2).sum()),
                "under40": int((e < 0.4).sum()),
                "p90": np.quantile(e, 0.9),
                "delta": d.mean(),
                "lo": lo,
                "hi": hi,
            }
        )
    table("comparisons.csv", rows)
    # Evaluate estimator uncertainty at the stimulus level, retaining paired masks.
    z = traces("swap")
    a = (z - y).sum(1)
    b = traces("lowswap")
    from followup import correction

    c = correction()(b)
    rng = np.random.default_rng(974)
    idx = rng.integers(0, 64, (3000, 64))
    risks = {}
    for name, p, v in [
        ("coarse", raw["coarse"], b),
        ("constrained", raw["constrained"], c),
        ("graph", *f["graph"]),
    ]:
        t = (v - p).sum(1)
        risks[name] = ((a - t) ** 2).mean(1)
        scores = 1 - risks[name][idx].sum(1) / (a * a).mean(1)[idx].sum(1)
        print(name, "skill interval", np.quantile(scores, [0.025, 0.975]))
    print(
        "skill increase interval",
        np.quantile(
            (risks["coarse"] - risks["constrained"])[idx].sum(1)
            / (a * a).mean(1)[idx].sum(1),
            [0.025, 0.975],
        ),
    )
    print(
        "hidden ratio CI",
        np.quantile(
            (a * a).mean(1)[idx].sum(1)
            / (y.sum(1) ** 2 + z.sum(1) ** 2).mean(1)[idx].sum(1),
            [0.025, 0.975],
        ),
    )
    # Conditional inverse coverage on in-support draws only.
    from inference import quantile

    rows = []
    for key, filename in [("large", "posterior.npz"), ("small", "small_posterior.npz")]:
        r = np.load(out / filename)
        y0 = np.load(out / "posterior.npz")["truth"]
        grid = (
            r["grid"]
            if key == "large"
            else np.array(
                [[a, b] for a in [0.7, 0.9, 1.1, 1.3] for b in [0.7, 0.9, 1.1, 1.3]]
            )
        )
        for model in (
            ["graph", "C", "B", "H", "secant"]
            if key == "large"
            else ["coarse", "constrained", "graph", "H"]
        ):
            prob = r["p" + model] if key == "large" else r[model]
            y0 = y0[: len(prob)]
            inside = ((y0 >= grid.min(0)) & (y0 <= grid.max(0))).all(1)
            low, high = [quantile(prob, grid, v) for v in (0.05, 0.95)]
            hit = (y0[:, None, :] >= low) & (y0[:, None, :] <= high)
            rows.append(
                {
                    "protocol": key,
                    "model": model,
                    "n": int(inside.sum()),
                    "a": hit[inside, :, 0].mean(),
                    "b": hit[inside, :, 1].mean(),
                }
            )
    table("conditional_coverage.csv", rows)


if __name__ == "__main__":
    main()
