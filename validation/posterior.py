"""Paired synthetic posterior experiment. Optional frozen state dictionaries stay local."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import zipfile

import numpy as np
import scipy
from scipy.special import logsumexp
from scipy.interpolate import PchipInterpolator
import torch

from data import features, observe
from demo_features import engineering
from directional import Net, law
import hh

from settings import ROOT

ARMS = ["dense", "A10", "point", "pchip", "sparse", "tempered", "overweighted"]
NOISE = [1.0, 3.0]
Q = np.arange(3176) / 50
LEVELS = np.linspace(0.85, 1.15, 7)
GAINS = np.array([(x, y) for y in LEVELS for x in LEVELS])
DRIVES = [7, 11, 15]


def draws():
    rng = np.random.default_rng(9104703)
    labels = rng.integers(49, size=10000)
    drive = rng.integers(3, size=10000)
    return labels, drive


def experiment():
    labels, drive = draws()
    params = np.vstack([np.c_[GAINS, np.full(49, a)] for a in DRIVES])
    return labels, drive, hh.simulate(params).reshape(3, 49, -1)


@torch.no_grad()
def reconstruct(models, inputs):
    x, bridge, scale = map(torch.from_numpy, engineering(inputs.reshape(-1, 45)))
    curves = []
    for model in models:
        pieces = [
            law(model, x[i : i + 8192], bridge[i : i + 8192], scale[i : i + 8192])[0]
            for i in range(0, len(x), 8192)
        ]
        curves.append(torch.cat(pieces).numpy())
    return np.mean(curves, axis=0).reshape(len(inputs), -1).astype(float)


def calculate(ids, models, bank):
    labels, drive, traces = bank
    result = []
    for sigma in NOISE:
        inputs, noisy, masks = [], [], []
        for j in ids:
            truth = traces[drive[j], labels[j]]
            i = observe(truth, "drop30", [9104704, int(j)])[0]
            y = truth + sigma * np.random.default_rng([9104705, int(j)]).normal(
                size=len(Q)
            )
            inputs.append(features(Q[i], y[i], sigma, DRIVES[drive[j]] / 10, Q))
            masks.append(i)
            noisy.append(y)
        predictions = [reconstruct(group, np.stack(inputs)) for group in models]
        panel = []
        for row, j in enumerate(ids):
            i, y = masks[row], noisy[row]
            candidates = traces[drive[j]]
            curves = np.column_stack(
                [y, *(p[row] for p in predictions), PchipInterpolator(Q[i], y[i])(Q)]
            )
            curves[i] = y[i, None]
            full = (
                candidates @ curves - 0.5 * (candidates**2).sum(1)[:, None]
            ) / sigma**2
            sparse = -0.5 * (((candidates[:, i] - y[i]) / sigma) ** 2).sum(1)
            scores = np.column_stack(
                [full, sparse, full[:, 1] * len(i) / len(Q), sparse * len(Q) / len(i)]
            )
            panel.append((scores - logsumexp(scores, axis=0)).T)
        result.append(panel)
    return np.asarray(result)


def fingerprint(weights):
    config = [
        platform.python_version(),
        platform.machine(),
        np.__version__,
        scipy.__version__,
        torch.__version__,
        ARMS,
        NOISE,
        torch.get_num_threads(),
        platform.platform(),
    ]
    digest = hashlib.sha256(json.dumps(config).encode())
    for path in sorted(ROOT.glob("*.py")) + [ROOT / "hh.cpp"] + weights:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def valid(path, ids, key):
    try:
        if (
            path.with_suffix(".sha256").read_text()
            != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            return False
        with np.load(path, allow_pickle=False) as data:
            p = data["logp"]
            return (
                str(data["identity"]) == key
                and np.array_equal(data["profile"], ids)
                and p.shape == (2, len(ids), 7, 49)
                and np.isfinite(p).all()
                and np.allclose(logsumexp(p, axis=-1), 0, atol=1e-7)
            )
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, TypeError):
        return False


def save(path, ids, key, logp):
    # Validate the staged pair first so a bad computation cannot replace a good batch.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        np.savez_compressed(staged, logp=logp, profile=ids, identity=key)
        digest = staged.with_suffix(".sha256")
        digest.write_text(hashlib.sha256(staged.read_bytes()).hexdigest())
        if not valid(staged, ids, key):
            raise ValueError(f"Invalid batch {path}")
        os.replace(staged, path)
        os.replace(digest, path.with_suffix(".sha256"))


def run(weights, output):
    paths = [
        weights / f"final-{name}-{seed}-usual.pt"
        for name in ["A10", "point"]
        for seed in range(5101, 5106)
    ]
    key = fingerprint(paths)
    output.mkdir(parents=True, exist_ok=True)
    models = []
    for n, name in enumerate(["A10", "point"]):
        group = []
        for path in paths[n * 5 : n * 5 + 5]:
            model = Net(name, 73)
            model.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")
            )
            group.append(model.eval())
        models.append(group)
    bank = experiment()
    for start in range(0, 10000, 32):
        ids = np.arange(start, min(start + 32, 10000))
        path = output / f"{start}.npz"
        if not valid(path, ids, key):
            save(path, ids, key, calculate(ids, models, bank))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.weights, args.output)
