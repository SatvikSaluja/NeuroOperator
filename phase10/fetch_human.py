"""Download only preregistered training and validation NWBs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import datetime, hashlib, json, subprocess

ROOT = Path("phase10")
CACHE = ROOT / "cache/human"
CACHE.mkdir(parents=True, exist_ok=True)
manifest = json.load(open(ROOT / "DANDI_DONORS.json"))
assets = [r for r in manifest["records"] if r["split"] in ("train", "validation")]
max_bytes = 300_000_000
deadline = datetime.datetime(2026, 12, 31, 20, tzinfo=datetime.timezone.utc)


def fetch(r):
    if datetime.datetime.now(datetime.timezone.utc) >= deadline:
        raise SystemExit("cutoff")
    f = CACHE / (r["asset_id"] + ".nwb")
    if not f.exists():
        tmp = f.with_suffix(".part")
        cp = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "1",
                "--max-time",
                "110",
                "--max-filesize",
                str(max_bytes),
                r["url"],
                "-o",
                str(tmp),
            ],
            capture_output=True,
        )
        if cp.returncode:
            return dict(
                asset_id=r["asset_id"],
                donor=r["donor"],
                split=r["split"],
                error=cp.stderr.decode()[-300:],
            )
        tmp.replace(f)
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(
        asset_id=r["asset_id"],
        donor=r["donor"],
        split=r["split"],
        sha256=h,
        bytes=f.stat().st_size,
    )


with ThreadPoolExecutor(4) as pool:
    out = list(pool.map(fetch, assets))
path = ROOT / "fetch_manifest.json"
path.write_text(json.dumps(out, indent=2) + "\n")
print(
    "train/validation assets",
    len(out),
    "download failures",
    sum("error" in r for r in out),
)
