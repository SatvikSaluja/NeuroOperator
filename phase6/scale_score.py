"""Sixteen-cell deployment. No teaching signal during the feedback loop."""

import feedback2 as fb
from base import cfg, guard, load, np, run, save
from feedback_train import checkpoint, model, torch

from evaluate import forecast, rmse, row, scores, write


@torch.no_grad()
def evaluate():
    d = load("ring")
    x, p, y = d["x"], d["p"], d["y"]
    tr = load("pair")
    assert not set(map(tuple, p.reshape(-1, 4))) & set(
        map(tuple, tr["p"].reshape(-1, 4))
    )
    n = len(p)
    boot = np.random.default_rng(242424).integers(n, size=(10000, n))
    data = {}
    for arm in ["original", "solo384", "matched384", "solo1536", "matched1536"]:
        for seed in cfg["seeds"]:
            guard()
            ms = [model(j, "original", seed).double() for j in range(2)]
            if arm != "original":
                for j, m in enumerate(ms):
                    m.load_state_dict(
                        torch.load(checkpoint(j, arm, seed), weights_only=True)[
                            "weights"
                        ]
                    )
            f = run / f"models/out-{arm}-{seed}.npz"
            if not f.exists():
                audit = []
                seq = []
                for start in range(0, n, 32):
                    sl = slice(start, start + 32)
                    seq.append(fb.integrate(ms, x[sl], p[sl], True, audit))

                def predict(a):
                    return np.stack(
                        [forecast(ms[j % 2], a[:, j], p[:, j]) for j in range(16)], 1
                    )

                off = predict(x)
                forced = predict(x + d["z"])
                save(
                    f,
                    lambda w: np.savez_compressed(
                        w,
                        online=np.concatenate(seq),
                        ignore=off,
                        forced=forced,
                        audit=max(audit),
                    ),
                )
            with np.load(f) as z:
                for mode in ["online", "ignore", "forced", "isolated"]:
                    a = z["ignore" if mode == "isolated" else mode]
                    t = d["solo"] if mode == "isolated" else y
                    e = rmse(a, t)
                    met = scores(a.reshape(-1, 128), t.reshape(-1, 128))
                    row(
                        "seed",
                        arm=arm,
                        mode=mode,
                        seed=seed,
                        E=e[:, ::2].mean(),
                        I=e[:, 1::2].mean(),
                        missed=met["true_spikes"] - met["matches"],
                        audit=float(z["audit"]),
                        **met,
                    )
                    data.setdefault((arm, mode), []).append(e.mean(1))
            print(arm, seed, flush=True)
    means = {k: np.mean(v, axis=0) for k, v in data.items()}
    for (arm, mode), v in means.items():
        for j, r in enumerate(v):
            row("cases", arm=arm, mode=mode, case=j, rmse=r)
        for control in ["original", "matched384", "solo384", "solo1536"]:
            if arm == control:
                continue
            delta = v - means[control, mode]
            lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975])
            row(
                "paired",
                arm=arm,
                mode=mode,
                control=control,
                mean=v.mean(),
                delta=delta.mean(),
                low=lo,
                high=hi,
                wins=int((delta < 0).sum()),
                primary=int(
                    (arm, mode, control) == ("matched1536", "online", "matched384")
                ),
            )
    write()


if __name__ == "__main__":
    evaluate()
