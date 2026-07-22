import json
import multiprocessing as mp
from pathlib import Path

from acquire import rows, run

if __name__ == "__main__":
    items = [
        ("A" + k, i, p[:4] + [99999, 0], 99999)
        for k, i, p, s in rows("hold")
        if k in ("test", "cal", "valid")
    ]
    Path("phase2/common.json").write_text(json.dumps(items))
    with mp.get_context("spawn").Pool(2) as pool:
        pool.map(run, items)
