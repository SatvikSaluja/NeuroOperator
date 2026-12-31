from common18 import *
import subprocess, hashlib, datetime, shutil

for row in json.load(open(P / os.getenv("PANEL18", "panel.json")))[
    int(sys.argv[1]) :: 2
]:
    guard()
    assert shutil.disk_usage(C).free > 80000000000
    folder = C / "fresh"
    folder.mkdir(exist_ok=True)
    f = folder / f"{row['cell']}.nwb"
    m = f.with_suffix(".json")
    if m.exists():
        continue
    url = "https://api.brain-map.org/api/v2/well_known_file_download/" + str(
        row["file"]
    )
    tmp = f.with_suffix(".part")
    if not f.exists():
        code = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "180",
                "--retry",
                "2",
                "--max-filesize",
                "700000000",
                url,
                "-o",
                str(tmp),
            ]
        )
        if code:
            print(row["cell"], "failed", code, flush=True)
            continue
        tmp.replace(f)
    with f.open("rb") as g:
        sha = hashlib.file_digest(g, "sha256").hexdigest()
    tmp = m.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                **row,
                url=url,
                sha256=sha,
                utc=datetime.datetime.fromtimestamp(
                    f.stat().st_mtime, datetime.timezone.utc
                ).isoformat(),
            )
        )
    )
    tmp.replace(m)
    print(row["cell"], "cached", flush=True)
