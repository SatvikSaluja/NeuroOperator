"""Separate p54 training replay and independent replication of the 128-case scores."""

import csv
import time

import numpy as np
import torch
from adapt_train import dataset
from cell_search import train
from common import MODELS, atomic, lock
from protocol import RESULT, locked
from stats5 import read


def main():
    table = locked()
    first = table["p54net"]["models"][0]
    a = torch.load(MODELS / (first + ".pt"), weights_only=True)
    name = "independent-" + first
    cfg = {**a["cfg"], "name": name}
    train(
        cfg,
        time.monotonic() + 600,
        lambda n, c: (dataset("p54", "train", c), dataset("p54", "val", 128)),
    )
    b = torch.load(MODELS / (name + ".pt"), weights_only=True)
    same = all(
        torch.equal(t, b["best"]["weights"][k]) for k, t in a["best"]["weights"].items()
    )
    _, truth, z, _ = read("val")
    err = {}
    for row in csv.DictReader((RESULT / "confirmation.csv").open()):
        k = row["method"]
        prediction = z[k].mean(0).sum(1)
        y = truth.sum(1)
        e = np.sqrt(((prediction - y) ** 2).sum(1) / (y * y).sum(1))
        err[k] = float(e.mean()) - float(row["mean"])
    result = {
        "trial": first,
        "same_weights": same,
        "same_history": a["history"] == b["history"],
        "confirmation_delta": err,
    }
    atomic(RESULT / "replication.json", result)
    print(result)
    assert max(map(abs, err.values())) < 1e-6 and same and result["same_history"]


if __name__ == "__main__":
    with lock("independent_fit"):
        main()
