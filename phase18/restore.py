"""Restore already-published manifest entries only. No new enrollment."""

from common18 import *
import hashlib, subprocess, shutil


def restore(r, file):
    guard()
    file.parent.mkdir(parents=True, exist_ok=True)
    dest = file if file.exists() else file.with_suffix(".restore")
    if dest != file:
        assert shutil.disk_usage(file.parent).free > 80_000_000_000
        assert r["url"].startswith(
            "https://api.brain-map.org/api/v2/well_known_file_download/"
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "180",
                "--retry",
                "2",
                "--max-filesize",
                "700000000",
                r["url"],
                "-o",
                str(dest),
            ],
            check=True,
        )
    with dest.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != r["sha256"]:
            raise RuntimeError(str(file) + " digest mismatch")
    if dest != file:
        dest.replace(file)


for folder, r in panel():
    target = Path(folder) / "cache" / f"{r['cell']}.nwb"
    restore(r, target if target.exists() else C / "archive" / target.name)
for group in ["fresh", "shift", "historical"]:
    for r in json.load(open(P / f"{group}_sources.json")):
        if "error" in r:
            continue
        file = C / "fresh" / f"{r['cell']}.nwb"
        if group == "historical":
            old = Path("phase9/cache") / file.name
            restore(r, old if old.exists() else C / "archive" / file.name)
        else:
            restore(r, file)
            meta = file.with_suffix(".json")
            if not meta.exists():
                meta.write_text(
                    json.dumps(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ["order", "eligible", "version"]
                        }
                    )
                )
