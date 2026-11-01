"""Matched finite-prior inversions on continuous and independent discrete truths."""

import csv, json
import numpy as np
from scipy.special import softmax, entr
from scipy.spatial.distance import cdist, pdist
from scipy.ndimage import maximum_filter
from scipy.stats import spearmanr
from assay import INVERSE
from cases import ORDER, GRID, signature, dest, persist, target
from protocol import locked, RESULT, ARCHIVE
from stats5 import read, fine, rel, compare, write, ci
from extra_hnn import REPLAYS

N = 64
DRAWS = 16
TIMES = np.arange(20, 76, 4)
SIGMA = 0.001
PAIRS = [
    ("D20net", "P4"),
    ("D20net", "C20"),
    ("D20", "C20"),
    ("D20net", "D20"),
    ("D20shift", "D20net"),
    ("gainloss", "paired"),
    ("F20net", "F20"),
    ("F20net", "P4"),
    ("F20net", "D20net"),
    ("mid8net", "mid8"),
    ("mid8net", "P4"),
    ("p54net", "p54"),
    ("p54net", "P4"),
    ("reference", "P4"),
    ("P2event", "P2nom"),
]


def posterior(obs, forecast, sig):
    # shape: schedule x draws x observation or schedule x candidate x observation.
    assert (
        obs.ndim == forecast.ndim == 3
        and obs.shape[0] == forecast.shape[0]
        and obs.shape[2] == forecast.shape[2]
    )
    dist = np.stack([cdist(a, b, "sqeuclidean") for a, b in zip(obs, forecast)])
    return softmax(-0.5 * dist / sig**2, axis=-1)


def marginals(probs):
    q = probs.reshape(*probs.shape[:-1], 8, 8)
    return np.stack([q.sum(-1), q.sum(-2)], axis=-2)


def quantile(v, u, within):
    a = np.cumsum(v, axis=-1)
    k = (a < u).sum(-1).clip(0, 7)
    take = lambda x: np.take_along_axis(x, k[..., None], axis=-1)[..., 0]
    mass = take(v)
    start = take(a) - mass
    frac = np.clip((u - start) / mass.clip(1e-30), 0, 1) if within else 0.5
    return 0.6 + 0.1 * (k + frac)


def rank(v, theta, within):
    c = ((theta - 0.6) * 10).clip(0.0, 7.999999999)
    k = c.astype(int)
    idx = np.broadcast_to(k[:, None, :, None], v.shape[:-1] + (1,))
    take = lambda x: np.take_along_axis(x, idx, axis=-1)[..., 0]
    mass = take(v)
    frac = (
        (c - k)[:, None] if within else np.random.default_rng(7712).random(mass.shape)
    )
    return (take(v.cumsum(-1)) - mass) + frac * mass


def extract():
    banks = {k: [] for k in INVERSE}
    for j in range(N):
        with np.load(dest(("final", j, "bank"))) as f:
            assert str(f["lock"]) == signature()
            np.testing.assert_array_equal(f["p"][:, :2], GRID)
            for k in INVERSE:
                banks[k].append(f[k].mean(0, dtype=float))
    return {k: np.stack(q) for k, q in banks.items()}


def diagnostics():
    locked()
    p, y, _, _ = read("final", n=N, models=[])
    truth = p[:, :2]
    banks = extract()
    support = np.stack([fine("final", i, "support") for i in range(N)])
    on_grid = banks["reference"][np.arange(N), ORDER]
    validation = rel(on_grid.sum(1), support.sum(1))
    print(
        "independent simulator support check, mean/max",
        validation.mean(),
        validation.max(),
        flush=True,
    )
    write("support_check.csv", [dict(i=i, rel=r) for i, r in enumerate(validation)])
    # Each grid target is an actual additional 40/ms HNN solve. The entire
    # forecast bank is computed without access to its index or response.
    estimates = dict(truth=truth)
    uncertainty = []
    curves = []
    contrasts = []
    perf = []
    errors = []
    for label, signal, theta in [
        ("continuous", y, truth),
        ("support", support, GRID[ORDER]),
    ]:
        noises = np.random.default_rng(683301 + (label == "support")).standard_normal(
            (N, DRAWS, 3, 80)
        )
        if label == "continuous":
            estimates["noise"] = noises[:, :, 0][:, :, TIMES]
        for sigma in [SIGMA, 0.0005, 0.002]:
            obs = signal.sum(1)[:, None, TIMES] + sigma * noises[:, :, 0][:, :, TIMES]
            raw = {}
            losses = {}
            keys = ["center"] + list(banks)
            for k in keys:
                if k == "center":
                    prob = np.full((N, DRAWS, len(GRID)), 1 / len(GRID))
                else:
                    bank = banks[k].sum(2)[:, :, TIMES]
                    prob = posterior(obs, bank, sigma)
                mean = prob @ GRID
                std = np.sqrt(np.maximum(prob @ (GRID**2) - mean**2, 0))
                mae = abs(mean - theta[:, None])
                err = mae.mean(1)
                losses[k] = np.column_stack([err.mean(-1), err])
                perf.append(
                    dict(
                        split=label,
                        method=k,
                        sigma=sigma,
                        n=N,
                        **compare(err.mean(-1)),
                        a=err[:, 0].mean(),
                        b=err[:, 1].mean(),
                        rmse=np.sqrt((mae**2).mean()),
                        map_mae=abs(GRID[prob.argmax(-1)] - theta[:, None]).mean(),
                    )
                )
                if sigma != SIGMA:
                    continue
                if label == "continuous":
                    estimates[k] = mean
                    for i in range(N):
                        errors.append(
                            dict(
                                i=i,
                                method=k,
                                a_error=err[i, 0],
                                b_error=err[i, 1],
                                mae=err[i].mean(),
                            )
                        )
                raw[k] = prob
                v = marginals(prob)
                pit = rank(v, theta, label == "continuous")
                edges = np.linspace(0, 1, 11)
                g = prob.reshape(N, DRAWS, 8, 8)
                # Eight-neighbor local grid maxima above 10% of the largest mass.
                modes = (
                    (maximum_filter(g, size=(1, 1, 3, 3), mode="nearest") == g)
                    & (g > 0.1 * g.max((-2, -1), keepdims=True))
                ).sum((-2, -1))
                for j, gain in enumerate(["a", "b"]):
                    hist = np.histogram(pit[:, :, j], edges)[0] / (N * DRAWS)
                    row = dict(
                        split=label,
                        method=k,
                        gain=gain,
                        post_sd=std[:, :, j].mean(),
                        entropy=entr(prob).sum(-1).mean(),
                        multi=(modes >= 2).mean() if k != "center" else None,
                        pit_mae=abs(hist - 0.1).mean(),
                        **{f"bin{i}": q for i, q in enumerate(hist)},
                    )
                    uncertainty.append(row)
                for width in [0.5, 0.8, 0.9, 0.95]:
                    for form in ["grid", "bin"]:
                        lo, hi = [
                            quantile(v, u, form == "bin")
                            for u in [(0.5 - width / 2), (0.5 + width / 2)]
                        ]
                        hit = (lo - 1.0e-12 <= theta[:, None]) & (
                            theta[:, None] <= hi + 1.0e-12
                        )
                        for j, gain in enumerate(["a", "b"]):
                            cov = hit[:, :, j].mean(1)
                            l, u = ci(cov)
                            curves.append(
                                dict(
                                    split=label,
                                    method=k,
                                    gain=gain,
                                    nominal=width,
                                    interval=form,
                                    coverage=cov.mean(),
                                    low=l,
                                    high=u,
                                    mean_width=(hi - lo)[:, :, j].mean(),
                                )
                            )
            for a, b in PAIRS + [(k, "center") for k in banks]:
                for j, gain in enumerate(["both", "a", "b"]):
                    d = (losses[a] - losses[b])[:, j]
                    contrasts.append(
                        dict(
                            split=label,
                            sigma=sigma,
                            candidate=a,
                            control=b,
                            gain=gain,
                            **compare(d),
                        )
                    )
            if sigma == SIGMA:
                persist(
                    RESULT / f"posterior_{label}.npz",
                    dict(**raw, grid=GRID, theta=theta, observations=obs),
                )
    persist(RESULT / "decode.npz", estimates)
    for name, items in [
        ("inversion", perf),
        ("inverse_paired", contrasts),
        ("uncertainty_inverse", uncertainty),
        ("coverage_inverse", curves),
        ("inverse_cases", errors),
    ]:
        write(name + ".csv", items)
    for r in perf:
        if r["split"] == "continuous" and r["sigma"] == SIGMA:
            print(r["method"], *np.round([r[k] for k in ["mean", "a", "b"]], 6))
    ambiguity(banks)
    design(banks, y, truth)


def ambiguity(banks):
    dtheta = pdist(GRID)
    candidates = np.where(dtheta >= 0.4)[0]
    pairs = np.column_stack(np.triu_indices(len(GRID), 1))
    rows = []
    for i, y in enumerate(banks["reference"]):
        aggregate = y.sum(1)
        grid = pdist(aggregate[:, TIMES]) / SIGMA
        j = candidates[np.argmin(grid[candidates])]
        a, b = pairs[j]
        rows.append(
            dict(
                i=i,
                row_a=int(a),
                row_b=int(b),
                gain_distance=dtheta[j],
                normalized_distance=grid[j],
                rms_noise_units=grid[j] / np.sqrt(len(TIMES)),
                full_relative=rel(aggregate[a], aggregate[b]),
                upper_relative=rel(y[a, 0], y[b, 0]),
                deep_relative=rel(y[a, 1], y[b, 1]),
            )
        )
    write("ambiguity.csv", rows)


def design(banks, truth_y, theta):
    def load(name):
        with (RESULT / name).open() as f:
            return list(csv.DictReader(f))

    f = next(
        r
        for r in load("forward.csv")
        if r["method"] == "D20net" and r["split"] == "final"
    )
    eff = {
        r["intervention"]: r
        for r in load("effects.csv")
        if r["model"] == "D20net" and r["h"] in ("", "0.04") and r["layer"] == "sum"
    }
    passes = (
        float(f["mean"]) < 0.05
        and float(eff["swap"]["skill"]) > 0.9
        and all(float(eff[k]["rel"]) < t for k, t in [("exc", 0.2), ("inh", 0.3)])
    )
    (RESULT / "design_gate.json").write_text(
        json.dumps(
            dict(
                passes=passes,
                model="D20net",
                fer=float(f["mean"]),
                swap=float(eff["swap"]["skill"]),
                exc=float(eff["exc"]["rel"]),
                inh=float(eff["inh"]["rel"]),
            ),
            indent=1,
        )
        + "\n"
    )
    if not passes:
        return
    designs = json.loads((ARCHIVE / "measurements.json").read_text())["plans"]
    channels = lambda z: np.concatenate([z.sum(-2, keepdims=True), z], axis=-2)
    noises = np.random.default_rng(683301).standard_normal((N, DRAWS, 3, 80))
    perf = []
    pairs = []
    store = {}
    for model in ["D20net", "reference", "F20net", "P4"]:
        bank = channels(banks[model])
        for sigma in [SIGMA, 0.0005, 0.002]:
            obs = channels(truth_y)[:, None] + noises * sigma
            err = {}
            for label, slots in designs.items():
                ch, t = np.array(slots).T
                post = posterior(obs[:, :, ch, t], bank[:, :, ch, t], sigma)
                loss = abs(post @ GRID - theta[:, None]).mean(1)
                err[label] = loss
                if sigma == SIGMA and model == "D20net":
                    store[label] = post @ GRID
            err["random_mean"] = np.mean(
                [err["random" + str(j)] for j in range(16)], axis=0
            )
            for name, z in err.items():
                loss = z.mean(1)
                perf.append(
                    dict(
                        model=model,
                        sigma=sigma,
                        design=name,
                        **compare(loss),
                        exc=z[:, 0].mean(),
                        inh=z[:, 1].mean(),
                    )
                )
                if name.startswith("random") or name in [
                    "uniform",
                    "uniform28",
                    "early",
                    "late",
                    "wide",
                ]:
                    continue
                for ctrl in [
                    "uniform",
                    "wide",
                    "uniform28",
                    "random_mean",
                    "paired_layers",
                    "HNN_agg",
                    "D20_agg",
                ]:
                    pairs.append(
                        dict(
                            model=model,
                            sigma=sigma,
                            candidate=name,
                            control=ctrl,
                            **compare(loss - err[ctrl].mean(1)),
                        )
                    )
    write("design.csv", perf)
    write("design_paired.csv", pairs)
    persist(RESULT / "design_estimates.npz", store)


def replay():
    locked()
    p, y, _, _ = read("final", n=N, models=[])
    raw = []
    summary = []
    effects = []
    losses = {}
    with np.load(RESULT / "decode.npz") as a:
        for model in REPLAYS:
            estimates = a[model][:, 0]
            loss = abs(estimates - p[:, :2]).mean(1)
            wave = []
            for i in range(N):
                with np.load(target(i, "mean_" + model)) as f:
                    np.testing.assert_array_equal(estimates[i], f["p"][:2])
                    wave.append(f["y"])
            wave = np.stack(wave).sum(1)
            err = rel(wave, y.sum(1))
            obs = y.sum(1)[:, TIMES] + a["noise"][:, 0] * SIGMA
            obs_err = np.sqrt(np.mean((wave[:, TIMES] - obs) ** 2, 1))
            losses[model] = err
            summary.append(
                dict(
                    method=model,
                    **compare(err),
                    mae=loss.mean(),
                    sparse_rmse=obs_err.mean(),
                    association=spearmanr(err, loss).statistic,
                )
            )
            for j, (l, e) in enumerate(zip(loss, err)):
                raw.append(
                    dict(
                        i=j,
                        method=model,
                        a_hat=estimates[j, 0],
                        b_hat=estimates[j, 1],
                        parameter_loss=l,
                        relative=e,
                        observed_rmse=obs_err[j],
                    )
                )
    for model, e in losses.items():
        for c in ["center", "P4", "D20"]:
            if c != model:
                effects.append(dict(method=model, control=c, **compare(e - losses[c])))
    write("replays.csv", summary)
    write("replay_cases.csv", raw)
    write("replay_paired.csv", effects)


if __name__ == "__main__":
    import sys

    replay() if "replay" in sys.argv else diagnostics()
