"""Independent SHA and shape checks. Reading a checksum never opens outcome arrays."""

import hashlib
import subprocess
from common import path, LOG, atomic
from plan import load, expand


def audit():
    plan = load()
    known = set(expand(plan))
    rows = {}
    with (LOG / "records.tsv").open() as f:
        for row in f:
            s, i, n, v, sec, sz, rss, dig = row.strip().split("\t")
            job = (s, int(i), int(n), v)
            assert job in known and (job not in rows or rows[job] == dig), job
            file = path(*job)
            assert file.stat().st_size == int(sz), file
            assert hashlib.sha256(file.read_bytes()).hexdigest() == dig, file
            rows[job] = dig
    assert rows.keys() == known, (len(rows), len(known), list(known - rows.keys())[:4])
    totals = {s: sum(j[0] == s for j in known) for s in plan["schedules"]}
    for name in (
        "SHA256SUMS",
        "phase2/SHA256SUMS",
        "phase3/SHA256SUMS",
        "phase4/SHA256SUMS",
    ):
        subprocess.run(["sha256sum", "--quiet", "-c", name], check=True)
    summary = dict(
        version=plan["version"],
        total=len(rows),
        by_split=totals,
        old_manifests_verified=4,
    )
    print(summary)
    atomic(LOG / "verified_store.json", summary)


if __name__ == "__main__":
    audit()
