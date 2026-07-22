import csv

import numpy as np
import torch
from events import events
from scipy.ndimage import gaussian_filter1d
from study import ck, out, predict, read

from evaluate import ci, metrics, norm, threshold
from train import features
from train import restore as old_model

configs = {
    "A": "A-nom-compact-512-mse-80",
    "B": "B-pop-compact-1024-mse-80",
    "C": "B-nom-compact-1024-mse-80",
    "H": "B-pop-hybrid-1024-long-80",
}
seeds = [11, 29, 67]


def write(file, rows):
    with (out / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fidelity(q, y):
    m = metrics(q, y)
    x, z = q.sum(1), y.sum(1)
    m["velocity"] = norm(np.diff(x) - np.diff(z)) / norm(np.diff(z))
    ph = lambda v: np.fft.rfft(v[:, 0])[:, 1:] * np.fft.rfft(v[:, 1])[:, 1:].conj()
    cross = ph(y)
    m["phase_rad"] = (abs(cross) * abs(np.angle(ph(q) * cross.conj()))).sum(1) / abs(
        cross
    ).sum(1)
    m["early"] = norm((x - z)[:, 20:45]) / norm(z[:, 20:45])
    m["late"] = norm((x - z)[:, 45:]) / norm(z[:, 45:])
    m["pre_rms"] = np.sqrt((x[:, :15] ** 2).mean(1))
    m["traj_length"] = abs(
        norm(np.diff(q, axis=-1).transpose(0, 2, 1)).sum(1)
        / norm(np.diff(y, axis=-1).transpose(0, 2, 1)).sum(1)
        - 1
    )
    return m


def summary(k, name, q, y):
    m = fidelity(q, y)
    lo, hi = ci(m["rel"])
    return dict(
        split=k,
        model=name,
        **{a: b.mean() for a, b in m.items()},
        lo=lo,
        hi=hi,
        success=(m["rel"] < 0.20).mean(),
        timely=(m["latency"] <= 2).mean(),
    )


@torch.no_grad()
def original(task, p):
    x = features(p)
    return np.stack(
        [
            (m(x) * s).numpy()
            for m, s, _ in [
                old_model("fixedfno" if task == "A" else "fno", seed) for seed in seeds
            ]
        ]
    )


def screen():
    rows = []
    for path in sorted(ck.glob("*.pt")):
        info = torch.load(path, weights_only=True)["info"]
        name = info["config"]
        p, y = read("fixedval" if name.startswith("A") else "val")
        q = predict(name, p, [info["seed"]])[0]
        rows.append(
            {
                **info,
                **summary("val", name, q[:, :, :: q.shape[-1] // 80], y[:, :, ::2]),
            }
        )
    write("ablation.csv", rows)


def width_model(mu, y):
    # Regress pointwise residual second moment on local and global signal scale.
    def design(x):
        v = gaussian_filter1d((x / 0.001) ** 2, 2, axis=1)
        t = np.arange(80)[None, :]
        return np.stack(
            np.broadcast_arrays(
                np.ones_like(x),
                v**0.5,
                v,
                v.mean(1, keepdims=True),
                (t < 16),
                (t >= 45),
                np.abs(np.gradient(x / 0.001, axis=1)),
            ),
            axis=2,
        )

    from scipy.optimize import nnls

    coef = nnls(design(mu).reshape(-1, 7), ((y - mu) / 0.001).ravel() ** 2)[0]
    return lambda q: 0.001 * np.sqrt(design(q) @ coef + 0.0025)


def risk(rows, task, store):
    get = lambda k: store[task + "_" + k].sum(2)
    truth = lambda k: store["truth_" + ("A" if task == "A" else "") + k].sum(1)
    scale = width_model(get("valid").mean(0), truth("valid"))
    for mode in ["constant", "adaptive", "spread"]:

        def sigma(q, mode=mode):
            if mode == "constant":
                return np.ones_like(q[0])
            if mode == "adaptive":
                return scale(q.mean(0))
            return q.std(0) + 0.0001

        cal = get("cal")
        score = (abs(cal.mean(0) - truth("cal")) / sigma(cal)).max(1)
        for level in [0.8, 0.9, 0.95]:
            radius = threshold(score, level)
            for k in ["test"] if task == "A" else ["test", "high", "double", "late"]:
                q = get(k)
                y = truth(k)
                mu = q.mean(0)
                half = radius * sigma(q)
                hit = (abs(mu - y) <= half).all(1)
                rel = norm(mu - y) / norm(y)
                order = norm(q.std(0)).argsort()
                high = read("Atest" if task == "A" else k)[0][:, 1] > 1
                score2 = 2 * half + 2 / (1 - level) * np.maximum(abs(mu - y) - half, 0)
                rows.append(
                    {
                        "task": task,
                        "split": k,
                        "method": mode,
                        "level": level,
                        "coverage": hit.mean(),
                        "width": 2 * half.mean(),
                        "IS": score2.mean(),
                        "pt": (abs(mu - y) <= half).mean(),
                        "lowB": hit[~high].mean(),
                        "highB": hit[high].mean(),
                        "risk": rel.mean(),
                        "half": rel[order[: len(y) // 2]].mean(),
                        "quarter": rel[order[: len(y) // 4]].mean(),
                    }
                )


def main():
    screen()
    store = {}
    rows = []
    bands = []
    comparisons = []
    for task, name in configs.items():
        for k in (
            ["valid", "cal", "test", "id"]
            if task == "A"
            else ["valid", "cal", "test", "id", "high", "double", "late"]
        ):
            split = ("fixedid" if k == "id" else "A" + k) if task == "A" else k
            p, y = read(split)
            q = predict(name, p, seeds)
            z = y[:, :, ::2]
            store[task + "_" + k] = q
            store["truth_" + ("A" if task == "A" else "") + k] = z
            if k in ("valid", "cal"):
                continue
            rows.append(summary(k, task, q.mean(0), z))
            if task in ("A", "B"):
                old = original(task, p).mean(0)
                rows.append(summary(k, "old" + task, old, z))
                store["old" + task + "_" + k] = old
            if k == "test":
                fine = predict(name, p, seeds, n=160).mean(0)
                fine_row = summary("fine", task, fine, y)
                for label in ["early", "late", "pre_rms"]:
                    fine_row[label] = ""
                rows.append(fine_row)
                if task == "B":
                    e = np.stack([events(v) for v in p])
                    # Shift only the jitter offsets between cases.
                    nominal = np.repeat(p[:, [2, 3]], [24, 21], 1)
                    e[:, :45] = nominal + np.roll(e[:, :45] - nominal, 1, axis=0)
                    wrong = predict(name, p, seeds, e).mean(0)
                    rows.append(summary(k, "permuted", wrong, z))
                    store["permuted"] = wrong
        risk(bands, task, store)
    for k in ["test", "id", "high", "double", "late"]:
        for t, u in [("B", "C"), ("B", "oldB"), ("H", "B")] + (
            [("A", "oldA")] if k in ("id", "test") else []
        ):
            y = store["truth_" + ("A" if t == "A" else "") + k]
            q = store[t + "_" + k].mean(0)
            r = store[u + "_" + k]
            if r.ndim == 4:
                r = r.mean(0)
            for metric in ["rel", "latency", "power", "L2", "L5"]:
                diff = fidelity(q, y)[metric] - fidelity(r, y)[metric]
                lo, hi = ci(diff)
                comparisons.append(
                    {
                        "split": k,
                        "model": t,
                        "baseline": u,
                        "metric": metric,
                        "diff": diff.mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    write("paired.csv", comparisons)
    write("scores.csv", rows)
    write("intervals.csv", bands)
    np.savez_compressed(out / "predictions.npz", **store)


if __name__ == "__main__":
    main()
