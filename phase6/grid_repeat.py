"""Reinitialize one preselected fit from scratch in an isolated temporary directory."""

from pathlib import Path
from tempfile import TemporaryDirectory

import grid_fit as g

original = g.torch.load(g.key("clock", 11), weights_only=True)
with TemporaryDirectory() as t:
    g.models = Path(t)
    g.fit(
        g.collect(range(96), [40, 160]),
        g.collect(range(96, 120), [40, 160]),
        "clock",
        11,
    )
    fresh = g.torch.load(g.key("clock", 11), weights_only=True)
assert fresh["history"] == original["history"]
assert fresh["epoch"] == original["epoch"]
for key in original["state"]:
    assert g.torch.equal(original["state"][key], fresh["state"][key])
print("clock 11: all validation values and best weights match exactly")
