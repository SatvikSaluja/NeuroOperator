from pathlib import Path
import subprocess, json, sys, hashlib, datetime, shutil

sys.path.insert(0, "phase18")
from common18 import guard

p = Path("phase19")
c = p / "cache/external"
c.mkdir(exist_ok=True)
for r in json.load(
    open(
        p
        / (
            "replication.json"
            if sys.argv[1] in ["screen", "replicate"]
            else "external.json"
        )
    )
)[int(sys.argv[2]) :: 2]:
    if r["role"] != sys.argv[1]:
        continue
    guard()
    if (p / "STOP").exists():
        raise SystemExit(75)
    f = c / (r["subject"] + ".nwb")
    key = f.with_suffix(".json")
    if key.exists():
        continue
    assert shutil.disk_usage(p).free > 20e9
    url = "https://api.dandiarchive.org/api/assets/" + r["asset"] + "/download/"
    tmp = f.with_suffix(".part")
    if not f.exists():
        status = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "180",
                "--max-filesize",
                "256000000",
                url,
                "-o",
                str(tmp),
            ]
        )
        if status or tmp.stat().st_size != r["size"]:
            print("failure", r["subject"], status, flush=True)
            continue
        tmp.replace(f)
    with f.open("rb") as g:
        sha = hashlib.file_digest(g, "sha256").hexdigest()
    q = key.with_suffix(".tmp")
    q.write_text(
        json.dumps(
            dict(
                **r,
                sha=sha,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                url=url,
            )
        )
    )
    q.replace(key)
    print(r["subject"], flush=True)
