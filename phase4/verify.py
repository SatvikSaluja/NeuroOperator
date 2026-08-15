"""Cross-check frozen predictions from individual arrays and refit one seed."""

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import state
import torch
from design import settings, traces
from followup import correction
from state import predictor, read, root


def error(q, y):
    return np.sqrt(np.sum((q.sum(1) - y.sum(1)) ** 2, 1) / np.sum(y.sum(1) ** 2, 1))


def verify():
    assert len(list((root / "data").glob("*.npz"))) == 1028
    p = np.loadtxt(root / "test.csv", delimiter=",")
    for k in ["new", "fit", "val"]:
        assert not set(p[:, 4]) & set(settings(k)[:, 4])
    for prefix in ["fine", "low", "fast"]:
        np.testing.assert_array_equal(read(prefix, 32, "p"), p)
        for k in ["", "swap"]:
            np.testing.assert_array_equal(
                read(prefix + k, 32, "e"), read("fine" + k, 32, "e")
            )
        for j in range(4):
            np.testing.assert_array_equal(
                read(prefix + str(j), 12, "e"), read("fine", 12, "e")
            )
    for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
        np.testing.assert_array_equal(
            *[np.sort(read(k, 32, "e")[:, l:r], 1) for k in ["fine", "fineswap"]]
        )
    pred = np.load(root / "pred.npz")
    with (root / "forward.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        q = pred[row["name"]]
        np.testing.assert_allclose(
            error(q[:32], read("fine")).mean(), float(row["rel"])
        )
        d = (read("fineswap") - read("fine")).sum(1)
        np.testing.assert_allclose(
            1 - ((d - (q[32:64] - q[:32]).sum(1)) ** 2).sum() / (d**2).sum(),
            float(row["skill"]),
            atol=1e-7,
        )
    for k in ["coarse", "memory", "constrained", "reset", "linear"]:
        post = np.load(root / "post.npz")
        np.testing.assert_allclose(post[k].sum(2), 1.0)
        np.testing.assert_allclose(
            read("rep" + k, 12, "p")[:, :2], post[k][:, 0] @ post["grid"]
        )
    for k in ["memory", "constrained", "reset"]:
        # b changes cannot affect L2.
        np.testing.assert_array_equal(pred[k][88:100, 0], pred[k][100:, 0])
    print("All record checks passed")
    for x, y in [(read("low"), read("fine")), (traces("lownew"), traces("new"))]:
        a = error(predictor("low", "memory")(x), y)
        b = error(correction()(x), y)
        idx = np.random.default_rng(190).integers(len(y), size=(10000, len(y)))
        print(
            len(y), a.mean(), b.mean(), np.percentile((a - b)[idx].mean(1), [2.5, 97.5])
        )
    with (
        tempfile.TemporaryDirectory() as temp,
        patch.object(state, "root", Path(temp)),
        patch.object(state, "seeds", [11]),
    ):
        state.train("low", "memory")
        for c in (1, 2):
            path = f"low-memory-11-{c}.pt"
            a, b = [torch.load(d / path, weights_only=True) for d in [root, Path(temp)]]
            assert a["history"] == b["history"] and all(
                torch.equal(v, b["state"][k]) for k, v in a["state"].items()
            )
    print("Exact GRU seed 11 refit, both branches")


if __name__ == "__main__":
    verify()
