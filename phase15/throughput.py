"""Run from each Dell project directory. Completed work, not CPU occupancy."""

import datetime, time, json
from pathlib import Path

switch = datetime.datetime.fromisoformat("2026-12-30T15:13:01+00:00").timestamp()
now = min(
    time.time(),
    datetime.datetime.fromisoformat("2026-12-30T15:22:19+00:00").timestamp(),
)
jobs = []
for f in Path("phase15/cache/jac").glob("*.npz"):
    d, i, loc, dt, h = f.stem.split("-")
    solves = 5 * (
        1
        + 2
        * int(d)
        * (1 + int(loc == "default" and float(dt) == 0.025 and float(h) == 0.001))
    )
    jobs.append((f.stat().st_mtime, solves, solves * round(64 / float(dt))))


def window(a, b):
    z = [x for x in jobs if a <= x[0] < b]
    return dict(
        seconds=int(b - a),
        files=len(z),
        traces=sum(x[1] for x in z),
        steps_per_second=round(sum(x[2] for x in z) / (b - a)),
    )


print(
    json.dumps(
        dict(
            completed=len(jobs),
            before=window(switch - 900, switch),
            after=window(switch, now),
        )
    )
)
