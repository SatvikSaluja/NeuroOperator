import datetime, hashlib, json, subprocess, pathlib, concurrent.futures

P = pathlib.Path(__file__).parent
C = P / "cache"
C.mkdir(exist_ok=True)
src = P.parent / "phase6/stress-v1/data/allen.json"
url = "https://api.brain-map.org/api/v2/data/query.json?criteria=model::ApiCellTypesSpecimenDetail,rma::options%5Bnum_rows%24eq%27all%27%5D"
if not src.exists() and not (P / "sources.json").exists():
    src = C / "allen.json"
    if not src.exists():
        subprocess.run(["curl", "-fsSL", url, "-o", src], check=True)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def choose():
    records = json.loads(src.read_text())["msg"]
    seen = {next(r["donor__id"] for r in records if r["specimen__id"] == 486940963)}
    cases = []
    for r in sorted(records, key=lambda r: r["specimen__id"]):
        d = r["donor__id"]
        if (
            d in seen
            or not d
            or not r["erwkf__id"]
            or r["donor__species"] != "Homo Sapiens"
            or r["structure__layer"] not in ["2", "3", "2/3"]
            or r["tag__dendrite_type"] != "spiny"
        ):
            continue
        seen.add(d)
        cases.append(
            dict(
                id=r["specimen__id"],
                donor=d,
                layer=r["structure__layer"],
                split="fit" if len(cases) < 8 else "test",
                url="https://api.brain-map.org/api/v2/well_known_file_download/"
                + str(r["erwkf__id"]),
            )
        )
        if len(cases) == 16:
            break
    return cases


manifest = P / "sources.json"
if manifest.exists():
    old = json.loads(manifest.read_text())
    if src.exists():
        assert old["metadata_hash"] == sha(src)
    cases = old["cases"]
else:
    cases = choose()


def fetch(r):
    p = C / f"{r['id']}.nwb"
    if r.get("failed"):
        return
    if not p.exists():
        tmp = p.with_suffix(".part")
        rc = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "110",
                "--max-filesize",
                "500000000",
                r["url"],
                "-o",
                tmp,
            ]
        )
        if rc:
            r["failed"] = rc
            return
        tmp.replace(p)
    h = sha(p)
    if "sha256" in r:
        assert r["sha256"] == h
    r.update(
        sha256=h,
        date=datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc)
        .date()
        .isoformat(),
    )
    print(r["id"], flush=True)


with concurrent.futures.ThreadPoolExecutor(2) as pool:
    list(pool.map(fetch, cases))
if not manifest.exists():
    manifest.write_text(
        json.dumps(dict(metadata=url, metadata_hash=sha(src), cases=cases), indent=2)
        + "\n"
    )
