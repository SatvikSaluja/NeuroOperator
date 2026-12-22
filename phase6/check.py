"""Re-fit the smallest E FNO from scratch under an independent checkpoint path."""

from pathlib import Path
from tempfile import TemporaryDirectory

import fit
import torch
from base import cfg, load, log

q = (0, "fno", cfg["seeds"][0], cfg["width"], 64, "all")
if q in list(fit.plan()):
    a = torch.load(fit.file(q), weights_only=True)
    with TemporaryDirectory() as tmp:
        fit.models = Path(tmp)
        fit.fit(q, load("train"), load("validation"))
        b = torch.load(fit.file(q), weights_only=True)
        assert a["history"] == b["history"]
        for k, v in a["best"].items():
            assert torch.equal(v, b["best"][k])
        print("Exact validation history and selected weights", q)
        log("replication", trial=q, matched=True)
