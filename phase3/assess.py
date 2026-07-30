import csv

import numpy as np
import torch
from design import base, settings, traces
from eval2 import configs, fidelity, predict
from fit import batch, load, seeds

from evaluate import ci, norm

out = base / "results"
kinds = ["pool", "weighted", "node", "instant", "shuffled", "graph", "paired", "secant"]


def table(name, rows):
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def patterns(tag, n=64):
    return np.stack([np.load(base / f"data/{tag}_{i}.npz")["e"] for i in range(n)])


def ensemble(name):
    members = [load(name, s) for s in seeds]

    def f(x, p):
        return sum(m(x, p) * scale for m, scale in members) / len(members)

    return f


def stats(y, q):
    m = fidelity(q, y)
    lo, hi = ci(m["rel"])
    return dict(
        **{k: v.mean() for k, v in m.items()},
        lo=lo,
        hi=hi,
        success=np.mean(m["rel"] < 0.4),
    )


def change(y, z, q, v):
    true = z - y
    pred = v - q
    den = np.mean(true**2)
    ratio = np.mean((true - pred) ** 2) / den
    corr = (true * pred).sum(1) / (norm(true) * norm(pred))
    strong = abs(true) > np.sqrt(np.mean(true**2, 1, keepdims=True))
    return {
        "skill": 1 - ratio,
        "amplitude": np.sqrt(np.mean(pred**2) / den),
        "cosine": corr.mean(),
        "direction": np.mean((np.sign(true) == np.sign(pred))[strong]),
        "hidden": np.mean(true**2) / (np.mean(y**2) + np.mean(z**2)),
        "risk": (np.mean((y - q) ** 2) + np.mean((z - v) ** 2))
        / (np.mean(y**2) + np.mean(z**2)),
    }


def effects(ys, raw):
    rows = []
    for name, (q, v) in raw.items():
        for layer in ["agg", "L2", "L5"]:
            func = lambda a, layer=layer: (
                a.sum(1) if layer == "agg" else a[:, int(layer == "L5")]
            )
            rows.append(dict(name=name, layer=layer, **change(*map(func, [*ys, q, v]))))
    return rows


@torch.no_grad()
def main():
    p = settings("new")
    g = torch.tensor(p[:, :2]).float()
    e = [patterns(k) for k in ["new", "swap"]]
    y, z = [traces(k) for k in ["new", "swap"]]
    raw = {}
    rows = []
    for k in ["B", "C", "H"]:
        q = predict(configs[k], p, seeds, e[0]).mean(0)
        raw[k] = (q, q.copy())  # exactly invariant to within-population label changes
    for pooled in [True, False]:
        x, w = [batch(p, u, pooled) for u in e]
        for k in kinds:
            if pooled != (k == "pool"):
                continue
            f = ensemble(k)
            raw[k] = (f(x, g).numpy(), f(w, g).numpy())
    for k, (q, v) in raw.items():
        for split, actual, pred in [("new", y, q), ("swap", z, v)]:
            rows.append(dict(name=k, split=split, **stats(actual, pred)))
    table("forward.csv", rows)
    table("effects.csv", effects([y, z], raw))
    pairs = []
    for name, reference in (
        [(n, "H") for n in kinds]
        + [("graph", k) for k in ["node", "instant", "shuffled", "weighted"]]
        + [("secant", "paired")]
    ):
        for k in ["rel", "L2", "L5", "latency", "power"]:
            d = fidelity(raw[name][0], y)[k] - fidelity(raw[reference][0], y)[k]
            lo, hi = ci(d)
            pairs.append(
                {
                    "model": name,
                    "ref": reference,
                    "metric": k,
                    "diff": d.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
    table("paired.csv", pairs)
    # Bootstrap difference-response skill over entire pairs.
    r = np.random.default_rng(912).integers(0, len(y), (3000, len(y)))
    skill = []
    for k, (q, v) in raw.items():
        a = (z - y).sum(1)
        b = (v - q).sum(1)
        delta = ((a - b) ** 2).mean(1)
        score = 1 - delta[r].sum(1) / (a**2).mean(1)[r].sum(1)
        lo, hi = np.percentile(score, [2.5, 97.5])
        skill.append({"model": k, "lo": lo, "hi": hi})
    table("change_ci.csv", skill)
    np.savez_compressed(
        out / "forward.npz", y=y, z=z, **{k: np.stack(v) for k, v in raw.items()}
    )
    table(
        "fits.csv",
        [
            torch.load(f, weights_only=True)["info"]
            for f in sorted((base / "ck").glob("*.pt"))
            if not f.name.startswith("mf")
        ],
    )


if __name__ == "__main__":
    main()
