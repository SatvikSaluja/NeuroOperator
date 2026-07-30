"""Reconstruct event features and refit one directed model in isolation."""

import tempfile
from pathlib import Path

import fit
import torch

if __name__ == "__main__":
    ref = torch.load(fit.base / "ck/graph11.pt", weights_only=True)
    fit.cache()
    data = torch.load("phase3/.cache-fit.pt", weights_only=True)
    with tempfile.TemporaryDirectory() as d:
        fit.base = Path(d)
        (fit.base / "ck").mkdir()
        fit.train("graph", 11, data)
        new = torch.load(fit.base / "ck/graph11.pt", weights_only=True)
        assert new["history"] == ref["history"]
        assert all(torch.equal(v, new["state"][k]) for k, v in ref["state"].items())
        print("Graph seed 11 exact weights and history")
