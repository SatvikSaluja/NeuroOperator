"""Deployment functions. Every feature is computed from a paid simulation or known stimulus.

The model specification lists its input solver explicitly. There is no
reference-label loader here. Returned members have shape (seed, case, layer, time).
"""

import sys
from functools import lru_cache
import numpy as np
import torch
from common import MODELS, LOG
from adapt_train import adaptive_input
from adaptive import integrate
from adapt_screen import configs
from cell_search import construct
from cells import features
from engine import run
from hybrid import rule
from learn import Patch, batch_input
from multitask import DenseCells
from refine import linear_predict
from solver_inputs import external
from transfer import policies

sys.path.insert(1, "phase4")


def shifts(p, v="base", e=None):
    return external(p, v) if e is None else e


@lru_cache(maxsize=1)
def fitted():
    from protocol import ARCHIVE
    import json

    p = ARCHIVE / "layer_coefficients.json"
    return json.loads(
        (p if p.exists() else LOG / "layer_coefficients.json").read_text()
    )


def chemistry(p, kind, v="base", e=None):
    """Specialized numerical simulations, including exogenous spike generation by default."""
    e = shifts(p, v, e)
    if kind == "D20" or kind == "C20":
        cfg = rule(20, "deliver3") if kind == "D20" else dict(n=20, kind="packed")
        z = run(p, variant=v, e=e, **cfg)
        # The event features used at training were measured at the PAID
        # coarse endpoint. Sensitivity/spike checks use actual emission times.
        mask = np.arange(64)[None, :] < z["counts"][:, None]
        ix = np.flatnonzero(e >= 0)
        z.update(
            times=np.r_[z["spikes"][mask] / 20 + 1.0e-10, e[ix]],
            gids=np.r_[np.repeat(np.arange(24), z["counts"]), ix + 24].astype("i2"),
            events=e,
            p=np.asarray(p),
            variant=v,
            n=20,
        )
        z["cell"] = z["cell"][:, :, ::4].astype("f")
        z["volt"] = z["volt"][:, ::4].astype("f")
        z["native"] = z["native"].astype("f")
        return z
    if kind == "exact":
        return run(p, variant=v, e=e, kind="packed")
    if kind == "direct":
        return run(p, variant=v, e=e, kind="full", n=40)
    if kind == "D20swift":
        z = integrate(p, v=v, e=e, lib="swift", **configs()["fixed2"])
        keep = z["gids"] < 24
        z["times"][keep] = (
            np.ceil((z["times"][keep] - 1.0e-10) * 20 - 1.0e-7) / 20 + 1.0e-10
        )
        for k in ["cell", "volt"]:
            z[k] = z[k].astype("f")
        return z
    if kind in ("F20", "F10", "Fvar"):
        cfg = fitted()[kind]
    else:
        cfg = policies[kind] if kind in policies else configs()[kind]
    z = integrate(p, v=v, e=e, lib="swift", **cfg)
    for k in ["cell", "volt", "dense"]:
        z[k] = z[k].astype("f")
    return z


def spec(source, kind="raw", models=()):
    return dict(source=source, kind=kind, models=list(models))


@lru_cache(maxsize=80)
def restore(label):
    file = MODELS / (label + ".pt")
    r = torch.load(file, weights_only=True)
    if "config" in r:
        cfg = r["config"]["cfg"]
        m = Patch(cfg, r["best"]["weights"]["center"].shape[2])
        assert r["step"] >= r["config"]["maxstep"] or label.startswith("h")
    else:
        cfg = r["cfg"]
        assert r["step"] == cfg["steps"], label
        m = (
            DenseCells(cfg["arm"])
            if cfg.get("model") == "DenseCells"
            else construct(cfg)
        )
    m.load_state_dict(r["best"]["weights"])
    return m.eval().requires_grad_(False)


@lru_cache(maxsize=12)
def old(name):
    if name == "linear":
        from controls import features as shifted

        beta = np.loadtxt("phase3/results/taps.csv", delimiter=",")

        def linear(z):
            return np.stack([shifted(z[:, j], 4) @ beta[j] for j in range(2)], 1)

        return linear
    if name == "constrained":
        from followup import correction

        return correction()
    if name in ["memory", "fast"]:
        from state import predictor

        return (
            predictor("low", "memory")
            if name == "memory"
            else predictor("fast", "fourier")
        )
    raise ValueError(name)


@lru_cache(maxsize=5)
def eventnet(tag):
    from eval2 import configs as cfg, seeds
    from study import restore as old_restore

    return [
        (m.eval().requires_grad_(False), scale)
        for m, scale in [old_restore(cfg[tag], seed) for seed in seeds]
    ]


@lru_cache(maxsize=12)
def weights(key):
    with np.load(MODELS / (key + ".npz")) as f:
        return dict(f)


@torch.no_grad()
def predict(q, z):
    source, kind, models = q["source"], q["kind"], q["models"]
    if source == "prior":
        from eval2 import configs as cfg
        from study import encode

        p = np.stack([a["p"] for a in z])
        e = np.stack([a["events"] for a in z])
        x = encode(p, cfg[kind].split("-")[1], 80, e)
        return np.stack(
            [
                torch.cat([m(v) for v in x.split(32)]).numpy() * s
                for m, s in eventnet(kind)
            ]
        )
    if kind in ["raw", "linear", "constrained", "memory", "fast"]:
        x = np.stack([a["y"] for a in z])
        return (x if kind == "raw" else old(kind)(x))[None]
    if kind in ["cells", "adaptive"]:
        f = [
            features(a, 20, str(a["variant"]))
            if kind == "cells"
            else adaptive_input(a, str(a["variant"]))
            for a in z
        ]
    elif kind in ["patch", "ridge"]:
        rep = restore(models[0]).cfg["rep"] if kind == "patch" else "dense"
        f = [batch_input(a, int(a["n"]), rep) for a in z]
        if kind == "ridge":
            return linear_predict(weights(models[0]), np.stack(f))[None]
    elif kind == "adaptive_ridge":
        x = np.stack(
            [a["cell"].reshape(2, 9, 80, 5).sum(1).transpose(0, 2, 1) for a in z]
        )
        return linear_predict(weights(models[0]), x)[None]
    else:
        raise ValueError(kind)
    x = torch.from_numpy(np.stack(f))
    g = torch.tensor((np.stack([a["p"][:2] for a in z]) - 1) / 0.4, dtype=torch.float32)

    def member(label):
        m = restore(label)
        blocks = []
        for u, w in zip(x.split(32), g.split(32)):
            out = m(u, w)
            blocks.append(out if kind == "patch" else out.sum(2))
        return torch.cat(blocks).numpy()

    return np.stack([member(label) for label in models])


def verified():
    from common import path
    from hybrid import record

    rows = []
    p = []
    for i in range(8):
        with np.load(path("val", i, 20)) as a:
            rows.append(dict(a))
            p.append(a["p"])
    for b in [
        spec("C20", "linear"),
        spec("C20", "constrained"),
        spec("C20", "memory"),
        spec("prior", "C"),
        spec("prior", "H"),
        spec("C20", "patch", ["curve8192"]),
        spec("C20", "cells", ["local-full-1-11-2048-3200"]),
    ]:
        ans = predict(b, rows)
        assert ans.shape[1:] == (8, 2, 80) and np.isfinite(ans).all()
        print(b["kind"], ans.shape, flush=True)
    for name in ["D20", "D20swift"]:
        for i, r in enumerate(p):
            z = chemistry(r, name)
            with np.load(record("val", i, 20, "deliver3")) as t:
                np.testing.assert_allclose(z["y"], t["y"], atol=1.0e-12)
                np.testing.assert_allclose(
                    features(z, 20), features(t, 20), atol=2.0e-6
                )
    print("coarse feature compatibility OK")


if __name__ == "__main__":
    verified()
