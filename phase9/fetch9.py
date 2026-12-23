import os
from pathlib import Path
import json, subprocess, hashlib, datetime, concurrent.futures

P = Path("phase9")
C = Path(os.environ.get("NEURO_EXTERNAL_CACHE", P / "cache"))
C.mkdir(exist_ok=True)


def guard():
    assert datetime.datetime.now(datetime.timezone.utc) < datetime.datetime(
        2026, 12, 29, 20, tzinfo=datetime.timezone.utc
    )
    for b in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(b.read_text()) < 35
            and (b.parent / "status").read_text().strip() == "Discharging"
        ):
            raise SystemExit(75)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def choose():
    old = json.load(open("phase7/sources.json"))
    src = Path("phase6/stress-v1/data/allen.json")
    if not src.exists():
        src = C / "allen.json"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "60", old["metadata"], "-o", src],
            check=True,
        )
    assert sha(src) == old["metadata_hash"]
    a = sorted(json.load(open(src))["msg"], key=lambda r: r["specimen__id"])
    seen = {r["donor"] for r in old["cases"]} | {
        r["donor__id"] for r in a if r["specimen__id"] == 486940963
    }
    rows = []
    for group in ["human5", "human23", "mouse5", "mouse23", "mouse5a"]:
        n = 0
        for r in a:
            d = r["donor__id"]
            if (
                not d
                or d in seen
                or not r["erwkf__id"]
                or r["donor__species"]
                != ("Homo Sapiens" if "human" in group else "Mus musculus")
                or r["structure__layer"]
                not in (["2", "3", "2/3"] if "23" in group else ["5"])
                or r["tag__dendrite_type"]
                != ("aspiny" if group.endswith("a") else "spiny")
            ):
                continue
            rows.append(
                dict(
                    group=group,
                    donor=d,
                    cell=str(r["specimen__id"]),
                    layer=r["structure__layer"],
                    url="https://api.brain-map.org/api/v2/well_known_file_download/"
                    + str(r["erwkf__id"]),
                )
            )
            seen.add(d)
            n += 1
            if n == 10:
                break
    n = 0
    for r in (
        json.load(open(P / "assets.json"))["results"]
        + json.load(open(P / "assets2.json"))["results"]
    ):
        d = r["path"].split("/")[0]
        if d in seen or "AAYYT" in d:
            continue
        seen.add(d)
        rows.append(
            dict(
                group="DANDI",
                donor=d,
                cell=r["asset_id"],
                path=r["path"],
                url="https://api.dandiarchive.org/api/assets/"
                + r["asset_id"]
                + "/download/",
            )
        )
        n += 1
        if n == 12:
            break
    return rows


def fetch(r):
    guard()
    f = C / (r["cell"] + ".nwb")
    tmp = f.with_suffix(".part")
    if not f.exists():
        result = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "1",
                "--max-time",
                "100",
                "--max-filesize",
                "300000000",
                r["url"],
                "-o",
                tmp,
            ],
            capture_output=True,
        )
        if result.returncode:
            return dict(r, error=result.stderr.decode()[-200:])
        tmp.replace(f)
    h = sha(f)
    assert r.get("sha256", h) == h
    if "date" in r:
        return r
    return dict(
        r,
        sha256=h,
        date=datetime.datetime.fromtimestamp(f.stat().st_mtime, datetime.timezone.utc)
        .date()
        .isoformat(),
    )


if __name__ == "__main__":
    guard()
    out = P / "sources.json"
    rows = json.load(open(out)) if out.exists() else choose()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(fetch, [r for r in rows if "error" not in r]))
    results += [r for r in rows if "error" in r]
    if out.exists():
        assert results == rows
    else:
        out.write_text(json.dumps(results, indent=2))
    print(len(results), sum("error" in r for r in results))
