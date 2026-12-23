import csv
from collections import defaultdict

import matplotlib.pyplot as plt
from base import D, T, cfg, dt, guard, load, log, np, path, run, time
from fit import features, file, plan, restore, torch
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

tables = defaultdict(list)


def row(name, **d):
    tables[name].append(d)


def write():
    for name, rows in tables.items():
        if not rows:
            continue
        with (run / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def extra(k, n):
    with np.load(path(k, 0)) as z:
        keys = z.files
    d = []
    for i in range(n):
        with np.load(path(k, i)) as z:
            d.append(dict(z))
    return {a: np.stack([z[a] for z in d]) for a in keys}


def rmse(a, b):
    return np.sqrt(((a - b) ** 2).mean(-1))


def ci(a):
    a = np.asarray(a)
    sample = np.random.default_rng(6719).choice(a, (4000, len(a))).mean(1)
    return dict(
        mean=a.mean(), lo=np.quantile(sample, 0.025), hi=np.quantile(sample, 0.975)
    )


def crossings(y):
    return (y >= 0) & (
        np.pad(y[..., :-1], [(0, 0)] * (y.ndim - 1) + [(1, 0)], constant_values=-65) < 0
    )


def scores(a, b):
    nt = nh = 0
    err = []
    for x, y in zip(crossings(a), crossings(b)):
        i = np.where(x)[0]
        j = np.where(y)[0]
        nt += len(j)
        nh += len(i)
        d = np.abs(i[:, None] - j) * dt
        r, c = linear_sum_assignment(np.where(d <= 1, d, 1e5))
        err.extend(d[r, c][d[r, c] <= 1])
    return dict(
        n=len(a),
        rmse=rmse(a, b).mean(),
        true_spikes=nt,
        pred_spikes=nh,
        matches=len(err),
        f1=2 * len(err) / (nt + nh) if nt + nh else "",
        mae_ms=np.mean(err) if err else "",
    )


def forecast(m, x, p):
    return (m(features(x, p, dtype=next(m.parameters()).dtype)).numpy() * 30.0 - 65).astype(float)


def compose(ms, d):
    x = d["x"].copy()
    p = d["p"]
    n = x.shape[1]
    y = np.empty_like(d["y"])
    counts = 0
    for t in range(0, T, D):
        for j in range(n):
            y[:, j, t : t + D] = forecast(ms[j % 2], x[:, j], p[:, j])[:, t : t + D]
        for j in range(n):
            spikes = crossings(y[:, j, : t + D])[:, t : t + D]
            for s, u in zip(*np.where(spikes)):
                if t + u + D < T:
                    x[s, (j + 1) % n, 1 + j % 2, t + u + D] += cfg["coupling"][j % 2]
                    counts += 1
    np.testing.assert_array_equal(x[:, :, 0], d["x"][:, :, 0])
    for j in range(n):
        expected = d["x"][:, (j + 1) % n, 1:].copy()
        expected[:, j % 2, D:] += cfg["coupling"][j % 2] * crossings(y[:, j])[:, :-D]
        np.testing.assert_array_equal(expected, x[:, (j + 1) % n, 1:])
        np.testing.assert_allclose(
            forecast(ms[j % 2], x[:, j], p[:, j]), y[:, j], atol=2e-3
        )
    return y, counts


def inverse(tag, c, a, d):
    obs = d["y"][:, c] + np.random.default_rng(931 + c).normal(0, 2, (len(a), T))
    grid = d["grid"]
    p = d["p"][:, c, :2]
    for sampling, idx in [
        ("early", slice(0, 64, 4)),
        ("late", slice(64, 128, 4)),
        ("spread", slice(0, 128, 8)),
        ("full", slice(None)),
    ]:
        sq = ((a[:, :, idx] - obs[:, None, idx]) ** 2).sum(-1)
        w = (
            softmax(-sq / 8, axis=1)
            if tag != "center"
            else np.full_like(sq, 1 / sq.shape[1])
        )
        mu = (w[:, :, None] * grid).sum(1)
        for j, g in enumerate(["ampa", "gabaa"]):
            err = np.abs(mu[:, j] - p[:, j])
            row(
                "recovery",
                method=tag,
                cell=c,
                observation=sampling,
                gain=g,
                sd=np.sqrt((w * (grid[:, :, j] - mu[:, j, None]) ** 2).sum(1)).mean(),
                **ci(err),
            )


def mechanism(tag, c, m, d, bank):
    x = d["x"][:, c]
    p = d["p"][:, c]
    step = cfg["h"]
    for j, g in enumerate(["ampa", "gabaa", "na", "k"]):
        delta = np.eye(4)[j] * step
        s = (forecast(m, x, p + delta) - forecast(m, x, p - delta)) / (2 * step)
        ref = d["jac"][:, j, c]
        row(
            "sensitivity",
            method=tag,
            cell=c,
            gain=g,
            relative=np.linalg.norm(s - ref) / np.linalg.norm(ref),
            cosine=(s * ref).sum()
            / max(1e-15, np.linalg.norm(s) * np.linalg.norm(ref)),
        )
    g = bank["grid"]
    n, k, _ = g.shape
    params = np.repeat(bank["p"][:, c], k, axis=0)
    params[:, :2] = g.reshape(-1, 2)
    a = forecast(m, np.repeat(bank["x"][:, c], k, axis=0), params).reshape(n, k, T)
    inverse(tag, c, a, bank)


def calibration(c, name, ensemble, datasets):
    yh = {k: v.mean(0) for k, v in ensemble.items()}
    absmax = {k: np.abs(v - datasets[k]["y"][:, c]).max(1) for k, v in yh.items()}
    a = absmax["calibration"]
    q = np.sort(a)[int(np.ceil(0.9 * (len(a) + 1))) - 1]
    for s in ("test", "novel"):
        risk = ensemble[s].std(0).max(1)
        e = rmse(yh[s], datasets[s]["y"][:, c])
        keep = np.argsort(risk)[: round(0.8 * len(e))]
        row(
            "calibration",
            model=name,
            cell=c,
            split=s,
            n=len(e),
            width_mv=2 * q,
            coverage=np.mean(absmax[s] <= q),
            risk_all=e.mean(),
            risk_kept=e[keep].mean(),
        )


def benchmark(q, m, d):
    c = q[0]
    cost = []
    for i in range(25):
        now = time.perf_counter()
        forecast(m, d["x"][i : i + 1, c], d["p"][i : i + 1, c])
        cost.append(time.perf_counter() - now)
    return np.mean(cost[1:])


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    datasets = {s: load(s) for s in cfg["splits"]}
    tr = datasets["train"]
    test = datasets["test"]
    n = cfg["splits"]["pair"]
    l5 = extra("layer5", n)
    paired = [datasets["pair"], extra("four", n)]
    clocks = {k: extra("clock" + str(k), n) for k in (20, 80)}
    main_models = defaultdict(list)
    for c in range(2):
        mean = np.broadcast_to(tr["y"][:, c].mean(0), test["y"][:, c].shape)
        row(
            "performance",
            trial="mean",
            cell=c,
            split="test",
            **scores(mean, test["y"][:, c]),
        )
        for tag in ["NEURON", "center"]:
            inverse(tag, c, datasets["bank"]["bank"][:, :, c], datasets["bank"])
    for q in plan():
        guard()
        c, name, seed, width, count, tag = q
        m = restore(q)
        key = file(q).stem
        s = torch.load(file(q), weights_only=True)
        x = test["x"][:, c]
        p = test["p"][:, c]
        y = test["y"][:, c]
        a = forecast(m, x, p)
        core = (
            width == cfg["width"] and count == cfg["splits"]["train"] and tag == "all"
        )
        if core:
            main_models[c, name].append(m)
        if core or tag == "derivative":
            mechanism(key, c, m, datasets["sensitivity"], datasets["bank"])
        for split in ["test", "novel"]:
            d = datasets[split]
            pred = forecast(m, d["x"][:, c], d["p"][:, c])
            row(
                "performance",
                trial=key,
                cell=c,
                split=split,
                **scores(pred, d["y"][:, c]),
            )
        row(
            "performance",
            trial=key,
            cell=c,
            split="layer5",
            **scores(a[:n], l5["y"][:, c]),
        )
        cnt = crossings(y).sum(1)
        for group, mask in [
            ("silent", cnt == 0),
            ("one", cnt == 1),
            ("low", (cnt >= 2) & (cnt <= 3)),
            ("high", cnt >= 4),
        ] + [(k, test["kind"][:, c] == j) for j, k in enumerate(cfg["stimuli"])]:
            if mask.any():
                row(
                    "regime", trial=key, cell=c, group=group, **scores(a[mask], y[mask])
                )
        cost = benchmark(q, m, tr)
        sim = extra("time" + cfg["cells"][c], 25)["cost"][1:].mean()
        row(
            "scaling",
            trial=key,
            cell=c,
            arch=name,
            seed=seed,
            params=s["params"],
            examples=s["n"],
            width=width,
            tag=tag,
            rmse=rmse(a, y).mean(),
            train_s=s["seconds"],
            solver_ms=sim * 1000,
            predict_ms=cost * 1000,
            speed=sim / cost,
            fit_break_even=int(np.ceil(s["seconds"] / (sim - cost)))
            if sim > cost
            else "",
            estimated_cold_break_even=int(
                np.ceil((s["seconds"] + s["n"] * sim) / (sim - cost))
            )
            if sim > cost
            else "",
        )
        if core:
            for grid, truth in [
                (20, clocks[20]["y"][:, c]),
                (40, y[:n]),
                (80, clocks[80]["y"][:, c]),
            ]:
                row("resolutions", trial=key, cell=c, grid=grid, **scores(a[:n], truth))
    for c in range(2):
        for name in cfg["models"]:
            ms = main_models[c, name]
            ens = {
                k: np.stack(
                    [
                        forecast(m, datasets[k]["x"][:, c], datasets[k]["p"][:, c])
                        for m in ms
                    ]
                )
                for k in ["calibration", "test", "novel"]
            }
            calibration(c, name, ens, datasets)
        for method, estimate in [
            ("coarse", clocks[20]["y"][:, c]),
            ("half_step", test["y"][:n, c]),
            ("richardson_order1", 2 * test["y"][:n, c] - clocks[20]["y"][:, c]),
        ]:
            row(
                "resolutions",
                trial=method,
                cell=c,
                grid=80,
                **scores(estimate, clocks[80]["y"][:, c]),
            )
    write()
    for name in ["tcn", "gru"]:
        if name not in cfg["models"]:
            continue
        for i, seed in enumerate(cfg["seeds"]):
            ms = [main_models[j, name][i] for j in range(2)]
            for d in paired:
                nc = d["y"].shape[1]
                alone = np.stack(
                    [
                        forecast(ms[j % 2], d["x"][:, j], d["p"][:, j])
                        for j in range(nc)
                    ],
                    1,
                )
                y, events = compose(ms, d)
                # Diagnostic upper bound on information: supply true incoming network events.
                oracle_inputs = d["x"].copy()
                for j in range(nc):
                    oracle_inputs[:, (j + 1) % nc, 1 + j % 2, D:] += (
                        cfg["coupling"][j % 2] * crossings(d["linked"][:, j])[:, :-D]
                    )
                oracle = np.stack(
                    [
                        forecast(ms[j % 2], oracle_inputs[:, j], d["p"][:, j])
                        for j in range(nc)
                    ],
                    1,
                )
                single = rmse(alone, d["y"]).mean(1)
                for mode, a in [
                    ("independent", alone),
                    ("coupled", y),
                    ("oracle_diagnostic", oracle),
                    ("ignore_edges", alone),
                    ("true_uncoupled", d["y"]),
                ]:
                    b = d["y"] if mode == "independent" else d["linked"]
                    change = rmse(a, b).mean(1) - single
                    row(
                        "composition",
                        arch=name,
                        seed=seed,
                        cells=nc,
                        mode=mode,
                        delivered=events if mode == "coupled" else 0,
                        **scores(a.reshape(-1, T), b.reshape(-1, T)),
                        **ci(change),
                    )
                r = d["linked"] - d["y"]
                pred = y - alone
                row(
                    "effects",
                    arch=name,
                    seed=seed,
                    cells=nc,
                    true_rms=np.sqrt((r * r).mean()),
                    pred_rms=np.sqrt((pred * pred).mean()),
                    skill=1 - ((r - pred) ** 2).sum() / (r * r).sum(),
                )
    write()
    plot()
    log("evaluated", rows={k: len(v) for k, v in tables.items()})


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for c, color in enumerate(["#147477", "#bf592f"]):
        r = sorted(
            [
                a
                for a in tables["scaling"]
                if a["cell"] == c
                and a["tag"] == "all"
                and a["arch"] == "fno"
                and a["seed"] == cfg["seeds"][0]
                and a["width"] == cfg["width"]
            ],
            key=lambda a: a["examples"],
        )
        axes[0].plot(
            [a["examples"] for a in r],
            [a["rmse"] for a in r],
            "o-",
            color=color,
            label=["L2 pyramidal", "L2 basket"][c],
        )
    axes[0].set(
        xlabel="Training schedules",
        ylabel="Mean voltage RMSE (mV)",
        title="FNO learning curve",
    )
    axes[0].legend()
    for name in ["gru", "tcn"]:
        r = [a for a in tables["composition"] if a["arch"] == name]
        if r:
            axes[1].plot(
                [1, 2, 4],
                [
                    np.mean(
                        [
                            a["rmse"]
                            for a in r
                            if a["cells"] == max(2, j)
                            and a["mode"] == ("independent" if j == 1 else "coupled")
                        ]
                    )
                    for j in [1, 2, 4]
                ],
                "o-",
                label=name.upper(),
            )
    axes[1].set(
        xticks=[1, 2, 4],
        xlabel="Cells (1 = disconnected)",
        ylabel="Mean voltage RMSE (mV)",
        title="Closed-loop transfer",
    )
    if tables["composition"]:
        axes[1].legend()
    fig.savefig(run / "cells.png", dpi=170)


if __name__ == "__main__":
    main()
