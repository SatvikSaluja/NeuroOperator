"""Offline paired exploration. No dependencies outside the browser."""

import csv
import json
from pathlib import Path

root = Path(__file__).parent
out = root / "grid-v1"


def get(table):
    with (out / (table + ".csv")).open() as f:
        return [
            {k: float(v) if k not in ("model", "control") else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


bundle = {k: get(k) for k in ["summary", "cases", "paired"]}
(out / "index.html").write_text(
    (root / "grid_view.html")
    .read_text()
    .replace("__DATA__", json.dumps(bundle, separators=(",", ":")))
)
