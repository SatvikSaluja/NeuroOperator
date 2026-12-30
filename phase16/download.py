from library import *
import subprocess, datetime, json, hashlib, h5py, sys

sys.path.insert(0, "phase9")
from windows9 import window

records = []
for row in json.load(open(P / "panel.json")):
    guard()
    if (P / "sources.json").exists():
        old = {r["cell"]: r for r in json.load(open(P / "sources.json"))}
        if row["cell"] in old and (C / f"allen{row['cell']}.npz").exists():
            records.append(old[row["cell"]])
            continue
    i = row["cell"]
    f = C / f"{i}.nwb"
    url = "https://api.brain-map.org/api/v2/well_known_file_download/" + str(
        row["file"]
    )
    rec = dict(**row, url=url)
    try:
        if not f.exists():
            tmp = f.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "1",
                    "--max-time",
                    "180",
                    "--max-filesize",
                    "700000000",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(f)
        with f.open("rb") as g:
            rec.update(
                utc=datetime.datetime.fromtimestamp(
                    f.stat().st_mtime, datetime.timezone.utc
                ).isoformat(),
                sha256=hashlib.file_digest(g, "sha256").hexdigest(),
            )
        with h5py.File(f) as z:
            rows = []
            failed = []
            rec["version"] = z["nwb_version"][()].decode()
            for k, u in z["stimulus/presentation"].items():
                if u["aibs_stimulus_name"][()].decode() != "Long Square":
                    continue
                try:
                    _, y, a, *_ = window(
                        u, z["acquisition/timeseries"][k], "Long Square", False
                    )
                except ValueError as e:
                    failed.append([k, str(e)])
                    continue
                if 20 <= a <= 1400:
                    rows.append((k, a / 1000, y))
            rows.sort(key=lambda v: hashlib.sha256(f"{i}:{v[0]}".encode()).digest())
            rec.update(
                order=[k for k, a, y in rows], failed=failed, eligible=len(rows) >= 7
            )
            save(
                C / f"allen{i}.npz",
                a=[a for k, a, y in rows],
                y=[y for k, a, y in rows],
            )
    except Exception as e:
        rec["error"] = repr(e)
    records.append(rec)
    print(i, len(rec.get("order", [])), rec.get("error", ""), flush=True)
    (P / "sources.json").write_text(json.dumps(records, indent=2))
