"""Replay the logged actions to check resource accounting without repeating any decisions."""

import csv
from collections import Counter
from pathlib import Path

P = Path("phase16")
cost = {"measure": 4, "verify": 1, "update": 1, "refresh": 2}


def check(file):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 576 and len({(r["i"], r["policy"]) for r in rows}) == 576
    summary = {}
    for row in rows:
        names = row["actions"].split()
        counts = Counter(names)
        total = sum(cost[k] for k in names)
        assert total <= 16 and total == 4 * float(row["spent"])
        for key in ("measure", "verify", "update"):
            assert counts[key] == int(row[key])
        fresh = False
        for k in names:
            if k == "refresh":
                fresh = True
            if k == "measure":
                fresh = False
        if "fresh_at_end" not in row:
            row["fresh_at_end"] = row["refresh"]
            row["refresh"] = str(counts["refresh"])
        assert (
            int(row["fresh_at_end"]) == int(fresh)
            and int(row["refresh"]) == counts["refresh"]
        )
        # A terminal check, refresh or measurement cannot change the emitted estimate without a later update.
        last = len(names) - 1 - names[::-1].index("update") if "update" in names else -1
        tail = sum(cost[k] for k in names[last + 1 :])
        g = summary.setdefault((row["system"], row["split"], row["policy"]), Counter())
        g.update(
            n=1,
            spent=total / 4,
            refresh=counts["refresh"],
            different=int(int(fresh) != counts["refresh"]),
            tail=tail / 4,
            nonzero=int(tail > 0),
        )
    return rows, [
        dict(
            system=n,
            split=s,
            policy=p,
            n=v["n"],
            mean_cost=v["spent"] / v["n"],
            mean_refreshes=v["refresh"] / v["n"],
            flag_differs_from_count=v["different"],
            profiles_spending_after_final_update=v["nonzero"],
            mean_cost_after_final_update=v["tail"] / v["n"],
        )
        for (n, s, p), v in summary.items()
    ]


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    records = []
    for name in ["heat", "lv", "hh", "hnn"]:
        path = P / f"budget-{name}.csv"
        if not path.exists():
            continue
        data, summary = check(path)
        if "fresh_at_end" not in path.read_text().splitlines()[0]:
            save(path, data)
        records.extend(summary)
    save(P / "action_audit.csv", records)
