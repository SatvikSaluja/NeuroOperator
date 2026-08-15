"""All inference uses identical schedules, gain candidates and noise."""

import csv
import json
import sys

import numpy as np
import torch
from assess import change, ensemble
from controls import features
from followup import correction
from inference import quantile
from probe import Transport, inputs
from sensitivity import compare, secant
from state import predictor, read, root

from evaluate import ci, metrics
from inverse import posterior

test = np.loadtxt(root / "test.csv", delimiter=",")
taps = np.loadtxt("phase3/results/taps.csv", delimiter=",")


def linear(z):
    return np.stack([features(z[:, j], 4) @ taps[j] for j in range(2)], 1)


def methods():
    return {
        "coarse": lambda z: z,
        "linear": linear,
        "constrained": correction(),
        "memory": predictor("low", "memory"),
        "reset": predictor("low", "reset"),
    }


def save(name, rows):
    with (root / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def pair(x, y):
    d = x - y
    return [float(u) for u in (d.mean(), *ci(d))]


def inverse(check):
    n = 12
    y = read("fine", n)
    obs = y.sum(1)[:, None, 20:76:4] + np.random.default_rng(940).normal(
        0, 0.001, (n, 16, 14)
    )
    grid = np.array([[0.7 + 0.2 * a, 0.7 + 0.2 * b] for a, b in np.ndindex(4, 4)])
    raw = read("bank", 192)
    jobs = []
    out = {}
    res = []
    err = {}
    rep = {}
    for name, f in methods().items():
        bank = f(raw).sum(1).reshape(n, 16, 80)
        post = np.array([posterior(o, b[:, 20:76:4], 0.001) for o, b in zip(obs, bank)])
        out[name] = post
        m = post @ grid
        theta = test[:n, None, :2]
        e = abs(theta - m)
        err[name] = e.mean((1, 2))
        cover = (
            (theta >= quantile(post, grid, 0.05))
            & (theta <= quantile(post, grid, 0.95))
        ).mean((0, 1))
        for i in range(n):
            jobs.append(["rep" + name, i, [*m[i, 0], *test[i, 2:]], 0.025])
        if check:
            rep[name] = metrics(read("rep" + name, n), y)["rel"]
        res.append(
            {
                "name": name,
                "mae": e.mean(),
                "a": e[:, :, 0].mean(),
                "b": e[:, :, 1].mean(),
                "ca": cover[0],
                "cb": cover[1],
            }
        )
    if not check:
        (root / "replay.json").write_text(json.dumps(jobs))
        np.savez_compressed(root / "post.npz", obs=obs, grid=grid, **out)
    else:
        for row in res:
            k = row["name"]
            row["replay"] = rep[k].mean()
            for ref in ["constrained", "linear", "coarse", "reset"]:
                for what, v in [("gain", err), ("replay", rep)]:
                    row[what + "_" + ref] = pair(v[k], v[ref])
        save("inverse", res)


def loadall(tag):
    return np.concatenate(
        [read(tag), read(tag + "swap"), *[read(tag + str(i), 12) for i in range(4)]]
    )


def energy(x):
    return (x.sum(1) ** 2).sum(1)


def boot(a, b):
    idx = np.random.default_rng(410).integers(len(a), size=(4000, len(a)))
    return np.percentile(a[idx].sum(1) / b[idx].sum(1), [2.5, 97.5])


def effects(y, z, q, v):
    d = change(y.sum(1), z.sum(1), q.sum(1), v.sum(1))
    for j in [0, 1]:
        d["skill" + str(j)] = change(y[:, j], z[:, j], q[:, j], v[:, j])["skill"]
    d["hiddenCI"] = boot(energy(z - y), energy(y) + energy(z)).tolist()
    d["skillCI"] = (1 - boot(energy(z - y - v + q), energy(z - y))[::-1]).tolist()
    return d


@torch.no_grad()
def graph():
    p = torch.tensor(test[:, :2]).float().repeat(2, 1)
    e = np.concatenate([read(k, 32, "e") for k in ["fine", "fineswap"]])
    data = np.tile(test, (2, 1))
    raw = {}
    for name in [
        "original",
        "kinetics",
        "trace",
        "loop",
        "graph",
        "node",
        "instant",
        "shuffled",
    ]:
        x = inputs(data, name not in ["kinetics", "trace", "loop"], e)
        if name in ["graph", "node", "instant", "shuffled"]:
            raw[name] = ensemble(name)(x, p).numpy()
            continue
        qs = []
        for seed in [11, 29]:
            ck = torch.load(root / f"ck/{name}{seed}.pt", weights_only=True)
            m = Transport(name)
            m.load_state_dict(ck["state"])
            qs.append((m(x, p) * ck["scale"]).numpy())
        raw[name] = np.mean(qs, 0)
    return raw


def forward():
    truth = loadall("fine")
    y, z = truth[:32], truth[32:64]
    low, fast = loadall("low"), loadall("fast")
    raw = {k: f(low) for k, f in methods().items()}
    raw.update(
        fast=fast,
        fastF=predictor("fast", "fourier")(fast),
        fastM=predictor("fast", "memory")(fast),
    )
    raw.update(graph())
    rows = []
    sens = []
    deltas = []
    abl = []

    def diff(x):
        return secant(x[64:].reshape(4, 12, 2, 80).swapaxes(0, 1), 0.04)

    ref = diff(truth)
    for k, x in raw.items():
        q, v = x[:32], x[32:64]
        scores = metrics(q, y)
        rows.append(
            dict(
                name=k,
                **{key: val.mean() for key, val in scores.items()},
                under20=sum(scores["rel"] < 0.2),
                swap=metrics(v, z)["rel"].mean(),
                **effects(y, z, q, v),
            )
        )
        if len(x) > 64:
            sens += compare(k, "fd.04", diff(x), ref)
        for label in [
            "constrained",
            "linear",
            "reset",
            "original",
            "coarse",
            "fast",
            "fastF",
        ]:
            comp = raw[label]
            for key in ["rel", "power", "L2", "L5", "latency"]:
                delta, l, h = pair(scores[key], metrics(comp[:32], y)[key])
                deltas.append(
                    {
                        "name": k,
                        "ref": label,
                        "metric": key,
                        "delta": delta,
                        "lo": l,
                        "hi": h,
                    }
                )
            c = energy(z - y - v + q) - energy(z - y - comp[32:64] + comp[:32])
            b = energy(z - y)
            l, h = boot(-c, b)
            deltas.append(
                {
                    "name": k,
                    "ref": label,
                    "metric": "skill",
                    "delta": -c.sum() / b.sum(),
                    "lo": l,
                    "hi": h,
                }
            )
            if min(len(x), len(comp)) > 64:
                for j in range(2):
                    c = energy((diff(x) - ref)[:, j]) - energy((diff(comp) - ref)[:, j])
                    b = energy(ref[:, j])
                    l, h = boot(c, b)
                    deltas.append(
                        {
                            "name": k,
                            "ref": label,
                            "metric": "squaredSensitivity" + str(j),
                            "delta": c.sum() / b.sum(),
                            "lo": l,
                            "hi": h,
                        }
                    )
    for k in ["low", "fast", "silent", "cap", "short", "slow", "flat", "delay"]:
        q, v = read(k, 12), read(k + "swap", 12)
        r = metrics(q, y[:12])["rel"]
        delta, l, h = pair(r, metrics(low[:12], y[:12])["rel"])
        abl.append(
            dict(
                name=k,
                rel=r.mean(),
                delta=delta,
                lo=l,
                hi=h,
                **effects(y[:12], z[:12], q, v),
            )
        )
    save("forward", rows)
    save("paired", deltas)
    save("physics", abl)
    save("sensitivity", sens)
    np.savez_compressed(root / "pred.npz", truth=truth, **raw)


if __name__ == "__main__":
    if "jobs" in sys.argv:
        inverse(False)
    else:
        inverse(True)
        forward()
