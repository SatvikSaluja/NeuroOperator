from pathlib import Path
from tempfile import TemporaryDirectory

import study
import torch

name = "B-pop-compact-1024-mse-80"
old = torch.load(study.key(name, 11), weights_only=True)
with TemporaryDirectory() as tmp:
    study.ck = Path(tmp)
    study.fit(name, 11)
    fresh = torch.load(study.key(name, 11), weights_only=True)
    assert all(torch.equal(t, fresh["state"][k]) for k, t in old["state"].items())
    assert old["history"] == fresh["history"]
    print("Exact match for B seed 11, validation history and checkpoint tensors.")
