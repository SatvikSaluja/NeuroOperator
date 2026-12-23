"""Read only. Run from any directory with Python 3 on Linux."""

import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent
print(datetime.now(timezone.utc).isoformat(timespec="seconds"))
for key, splits, fits, forecast in [
    (
        "count-v1",
        dict(
            count=384,
            uniform=384,
            mixedring=256,
            timing=512,
            delay=256,
            refinement=64,
            fine320=64,
        ),
        12,
        36,
    ),
    ("scale-v1", dict(pair=1536, ring=128, cal=128, shift=128), 36, 21),
    ("delta-v1", dict(train=384, test=192, mixedring=96, fine=192), 12, 9),
    ("long-v1", dict(ring=256), 12, 9),
    ("long-v2", dict(ring=256), 12, 9),
]:
    d = root / key
    n = Counter(p.stem.split("-")[0] for p in (d / "data").glob("*.npz"))
    models = d / "models"
    print(key, " ".join(f"{k} {n[k]}/{size}" for k, size in splits.items()))
    pattern = "double-*.npz" if key == "count-v1" else "*.npz"
    print(
        " fits",
        len([f for f in models.glob("*.pt") if not f.name.startswith("last-")]),
        "/",
        fits,
        " forecasts",
        len(list(models.glob(pattern))),
        "/",
        forecast,
    )
    if key.startswith("long") and (d / "train.log").exists():
        lines = (d / "train.log").read_text().splitlines()
        if lines:
            print(" latest seed / cell / epoch / train RMSE", lines[-1])
    if (d / "paired.csv").exists():
        with (d / "paired.csv").open() as f:
            for row in csv.DictReader(f):
                if row["primary"] == "1":
                    print(
                        " primary",
                        row["arm"],
                        "minus",
                        row["control"],
                        *[round(float(row[k]), 4) for k in ["delta", "low", "high"]],
                    )
    for file in d.glob("*.log"):
        if "Traceback" in file.read_text() and "failure" not in file.name:
            print(" review", file)
print("Current Python workers")
for p in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        cmd = p.read_bytes().decode(errors="ignore").split("\0")
    except OSError:
        continue
    if (
        len(cmd) > 1
        and "python" in cmd[0]
        and cmd[1].startswith("phase6/")
        and not cmd[1].endswith("progress.py")
    ):
        print(p.parent.name, *cmd[1:])
