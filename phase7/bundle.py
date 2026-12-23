"""Maintainer utility. Freeze only required synthetic inputs from Phase 6."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib

p = Path("phase7")
patterns = [
    "cells-v1/models/?-gru-*-24-512-all.pt",
    "long-v2/models/*-9216.pt",
    "grid-v1/models/*.pt",
    "cells-v1/data/threshold-*.npz",
    "threshold-v2/models/?-random-*.pt",
    "threshold-v2/models/?-target-*.pt",
    "check-v1/data/*16-*.npz",
]
patterns += ["stress-v1/data/" + k + "16-*.npz" for k in ["cal", "test", "general"]]
patterns += ["stress-v1/models/" + k + "-*.pt" for k in ["mixed", "jitter", "rollout"]]
files = {f for pat in patterns for f in Path("phase6").glob(pat)}
files.update(
    f
    for f in Path("phase6/grid-v1/data").glob("*.npz")
    if f.stem.split("-")[0] in ["fast", "ref"]
    and f.stem.split("-")[1].isdigit()
    and int(f.stem.split("-")[1]) >= 96
)
out = p / "inputs.zip"
with ZipFile(out, "w", ZIP_DEFLATED) as z:
    for f in sorted(files):
        z.write(f)
(p / "inputs.sha256").write_text(
    hashlib.sha256(out.read_bytes()).hexdigest() + "  phase7/inputs.zip\n"
)
