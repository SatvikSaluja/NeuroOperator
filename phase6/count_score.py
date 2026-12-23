"""Compare frozen and newly trained models on common ring inputs."""

import feedback2 as fb
from base import cfg, guard, load, np, root, run, save
from train2 import model, torch

from evaluate import forecast, rmse, row, scores, write


@torch.no_grad()
def evaluate():
    d = load("mixedring")
    p, x = d["p"], d["x"]
    n = len(p)
    train = load("count")
    assert not set(map(tuple, p.reshape(-1, 4))) & set(
        map(tuple, train["p"].reshape(-1, 4))
    )
    g = np.array(cfg["coupling"])
    boot = np.random.default_rng(532671).integers(n, size=(10000, n))
    for task, delay, scale in [("standard", 4, 1), ("stress", 8, 1.5)]:
        fb.D = delay
        cfg["coupling"] = (g * scale).tolist()
        by = {}
        for arm in ["solo", "donor", "shuffled", "matched", "count", "uniform"]:
            base = run if arm in ("count", "uniform") else root / "feedback-v3"
            for seed in cfg["seeds"]:
                guard()
                ms = [model(j, "original", seed).double() for j in range(2)]
                for j, m in enumerate(ms):
                    ck = base / f"models/{arm}-{j}-{seed}.pt"
                    m.load_state_dict(torch.load(ck, weights_only=True)["weights"])
                f = run / f"models/double-{task}-{arm}-{seed}.npz"
                if not f.exists():
                    audits = []
                    pred = []
                    for start in range(0, n, 64):
                        s = slice(start, start + 64)
                        pred.append(fb.integrate(ms, x[s], p[s], True, audits))
                    online = np.concatenate(pred)
                    forced = x + d[task + "_in"]
                    diag = np.stack(
                        [forecast(ms[j % 2], forced[:, j], p[:, j]) for j in range(8)],
                        1,
                    )
                    save(
                        f,
                        lambda w: np.savez_compressed(
                            w, online=online, diagnostic=diag, audit=max(audits)
                        ),
                    )
                with np.load(f) as z:
                    for mode in ["online", "diagnostic"]:
                        y = d[task]
                        r = z[mode]
                        v = rmse(r, y)
                        by.setdefault((arm, mode), []).append(v.mean(1))
                        met = scores(r.reshape(-1, 128), y.reshape(-1, 128))
                        row(
                            "seed",
                            task=task,
                            mode=mode,
                            arm=arm,
                            seed=seed,
                            audit=float(z["audit"]),
                            E=v[:, ::2].mean(),
                            I=v[:, 1::2].mean(),
                            **met,
                        )
                print(task, arm, seed, flush=True)
        avg = {k: np.mean(v, 0) for k, v in by.items()}
        for (arm, mode), v in avg.items():
            for i, value in enumerate(v):
                row("cases", task=task, mode=mode, arm=arm, index=i, rmse=value)
            for other in ["donor", "shuffled", "uniform", "solo"]:
                if arm == other:
                    continue
                diff = v - avg[other, mode]
                lo, hi = np.quantile(diff[boot].mean(1), [0.025, 0.975])
                row(
                    "paired",
                    task=task,
                    mode=mode,
                    arm=arm,
                    control=other,
                    mean=v.mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    wins=int((diff < 0).sum()),
                    primary=int(
                        (task, mode, arm, other)
                        == ("standard", "online", "count", "donor")
                    ),
                )
    write()


if __name__ == "__main__":
    evaluate()
