"""Independent nested ring benchmark. Simulator events only enter diagnostics."""

import numpy as np
from base import cfg, guard, log, path, save, stimulus, sys

initial = np.array(cfg["coupling"])


def setup(mod, name):
    mod.D, scale = cfg["protocols"][name]
    cfg["coupling"] = (initial * scale).tolist()


def delivered(x, y):
    z = x.copy()
    for j in range(len(x)):
        times = (
            np.flatnonzero(np.diff(np.r_[False, y[j] >= 0].astype(int)) == 1) + delay
        )
        z[(j + 1) % len(x), 1 + j % 2, times[times < y.shape[-1]]] += cfg["coupling"][
            j % 2
        ]
    return z


def generate(n):
    global delay
    import sim

    cells = [sim.Cell(j) for j in range(n)]
    for i in range(cfg["splits"]["pair"]):
        guard()
        f = path(f"n{n}", i)
        if f.exists():
            continue
        x, p, _ = map(np.stack, zip(*(stimulus("pair", i, j) for j in range(n))))
        d = dict(x=x, p=p)
        d["solo"], _ = sim.solve(cells, x, p)
        for name in cfg["protocols"]:
            setup(sim, name)
            delay = sim.D
            y, c = sim.solve(cells, x, p, True)
            z = delivered(x, y)
            np.testing.assert_array_equal(sim.solve(cells, z, p)[0], y)
            d[name] = y
            d[name + "_s"] = c
        save(f, lambda w: np.savez_compressed(w, **d))
    log("replayed", n=n, schedules=cfg["splits"]["pair"])


if __name__ == "__main__" and sys.argv[2] != "eval":
    generate(int(sys.argv[2]))


def evaluate():
    global delay
    import feedback2 as fb
    import torch
    from train2 import model

    from evaluate import ci, forecast, rmse, row, scores, write

    torch.set_grad_enabled(False)
    prev = None
    for n in cfg["sizes"]:
        rows = []
        for i in range(cfg["splits"]["pair"]):
            with np.load(path(f"n{n}", i)) as d:
                rows.append(dict(d))
        x, p, solo = [np.stack([r[k] for r in rows]) for k in ("x", "p", "solo")]
        if prev is not None:
            np.testing.assert_array_equal(x[:, : n // 2], prev)
        prev = x
        for name in cfg["protocols"]:
            setup(fb, name)
            delay = fb.D
            y = np.stack([r[name] for r in rows])
            oracle = np.stack([delivered(a, b) for a, b in zip(x, y)])
            by = {}
            for seed in cfg["seeds"]:
                guard()
                ms = [model(j, "original", seed) for j in range(2)]

                def predict(z):
                    return np.stack(
                        [forecast(ms[j % 2], z[:, j], p[:, j]) for j in range(n)], 1
                    )

                a = fb.integrate(ms, x, p, True)
                b = predict(x)
                for label, pred, ref in [
                    ("online", a, y),
                    ("oracle", predict(oracle), y),
                    ("ignore", b, y),
                    ("single", b, solo),
                ]:
                    by.setdefault(label, []).append(rmse(pred, ref).mean(1))
                    row(
                        "ring_seed",
                        size=n,
                        protocol=name,
                        seed=seed,
                        mode=label,
                        **scores(pred.reshape(-1, 128), ref.reshape(-1, 128)),
                    )
            avg = {k: np.mean(v, 0) for k, v in by.items()}
            for i in range(len(x)):
                row(
                    "ring_case",
                    size=n,
                    protocol=name,
                    index=i,
                    **{k: v[i] for k, v in avg.items()},
                )
            row(
                "ring_summary",
                size=n,
                protocol=name,
                **{k: v.mean() for k, v in avg.items()},
                **ci(avg["online"] - avg["oracle"]),
            )
    write()


if __name__ == "__main__" and sys.argv[2] == "eval":
    evaluate()
