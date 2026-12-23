"""Keep intervention pairs intact throughout training, evaluation and resampling."""

from base import cfg, guard, load, np, run, save
from delta_fit import get, torch
from feedback2 import integrate

from evaluate import forecast, rmse, row, scores, write


@torch.no_grad()
def evaluate():
    cfg["splits"]["mixedring"] = cfg["splits"]["ring"]
    tr, d, r = [load(k) for k in ["train", "test", "mixedring"]]
    p = np.concatenate([a["p"].reshape(-1, 4) for a in [tr, d, r]])
    assert len(np.unique(p, axis=0)) == len(p)
    y = d["y"]
    actual = y[:, 1] - y[:, 0]
    norm = lambda x: np.mean(x * x, axis=(1, 2))
    mag = norm(actual)
    rng = np.random.default_rng(921003)
    w = rng.multinomial(len(d["x"]), np.full(len(d["x"]), 1 / len(d["x"])), 10000)
    b = rng.integers(len(r["x"]), size=(10000, len(r["x"])))
    vals = {}
    for a in ["frozen", "plain", "difference"]:
        errors = []
        wave = []
        ring = []
        sizes = []
        for seed in cfg["seeds"]:
            guard()
            ms = [get(c, a, seed).double().eval() for c in range(2)]
            pred = np.stack(
                [
                    forecast(
                        m,
                        d["x"][:, :, c].reshape(-1, 3, 128),
                        np.repeat(d["p"][:, c], 2, 0),
                    ).reshape(-1, 2, 128)
                    for c, m in enumerate(ms)
                ],
                2,
            )
            delta = pred[:, 1] - pred[:, 0]
            errors.append(norm(delta - actual))
            sizes.append(norm(delta))
            wave.append(rmse(pred, y).mean((1, 2)))
            audit = []
            online = integrate(ms, r["x"], r["p"], True, audit)
            ring.append(rmse(online, r["standard"]).mean(1))
            met = scores(online.reshape(-1, 128), r["standard"].reshape(-1, 128))
            row(
                "seed",
                arm=a,
                seed=seed,
                delta=np.sqrt(errors[-1].mean() / mag.mean()),
                wave=wave[-1].mean(),
                audit=max(audit),
                **met,
            )
            save(
                run / f"models/out-{a}-{seed}.npz",
                lambda f: np.savez_compressed(f, pred=pred, online=online),
            )
        e = np.array(errors)
        vals[a] = dict(
            relative=np.sqrt((w @ e.T) / (w @ mag)[:, None]).mean(1),
            wave=w @ np.mean(wave, 0) / len(y),
            ring=np.mean(ring, 0)[b].mean(1),
        )
        row(
            "summary",
            arm=a,
            relative=np.sqrt(e.mean(1) / mag.mean()).mean(),
            ratio=np.sqrt(np.mean(sizes, 1) / mag.mean()).mean(),
            wave=np.mean(wave),
            ring=np.mean(ring),
        )
    for a, c in [
        ("difference", "plain"),
        ("difference", "frozen"),
        ("plain", "frozen"),
    ]:
        for k in vals[a]:
            lo, hi = np.quantile(vals[a][k] - vals[c][k], [0.025, 0.975])
            row("interval", arm=a, control=c, metric=k, low=lo, high=hi)
    write()


if __name__ == "__main__":
    evaluate()
