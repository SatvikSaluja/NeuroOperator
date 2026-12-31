"""Check numerical IDs against acquisition clocks for mouse donors."""

import csv, sys, h5py
from pathlib import Path

sys.path.insert(0, "phase18")
from common18 import write, cells, guard

roles = {
    int(r["donor"]): r["role"]
    for r in csv.DictReader(open("phase19/split.csv"))
    if r["role"] in ["train", "evaluation"]
}
rows = []
for group in ["phase15", "phase16", "fresh"]:
    for r, z in cells(group):
        if r["donor"] not in roles:
            continue
        guard()
        d = Path("phase18/cache/fresh") if group == "fresh" else Path(group) / "cache"
        p = d / f"{r['cell']}.nwb"
        with h5py.File(p) as f:
            for s in r["order"]:
                ts = f["acquisition/timeseries/" + s + "/starting_time"]
                rows.append(
                    dict(
                        donor=r["donor"],
                        role=roles[r["donor"]],
                        sweep=s,
                        index=int(s.split("_")[-1]),
                        start=float(ts[()].item()),
                    )
                )
write(Path("phase20/mouse_clock.csv"), rows)
