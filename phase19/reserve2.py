from reserve import *

extra = []
counts = []
for did in ["000769", "001359", "001855"]:
    meta = load(C / (did + "-info.json"))
    assets = load(C / (did + "-assets.json"))
    assert not assets["next"] and "spdx:CC-BY-4.0" in meta["license"]
    allids = set()
    candidate = {}
    for x in sorted(assets["results"], key=lambda x: x["path"]):
        if not x["path"].endswith("icephys.nwb"):
            continue
        s = x["path"].split("/")[0]
        allids.add(s)
        if key(s) in used or key(x["asset_id"]) in used:
            continue
        candidate.setdefault(s, x)
    for j, s in enumerate(
        sorted(
            candidate, key=lambda s: hashlib.sha256(("phase19/" + s).encode()).digest()
        )
    ):
        r = candidate[s]
        used.add(key(s))
        extra.append(
            dict(
                did=did,
                version=meta["version"],
                subject=s,
                asset=r["asset_id"],
                size=r["size"],
                path=r["path"],
                role="screen" if j == 0 else "replicate",
            )
        )
    counts.append(
        dict(
            did=did, raw=len(allids), eligible=len(candidate), citation=meta["citation"]
        )
    )
print([(x["did"], x["eligible"]) for x in counts])
for f, v in [("replication", extra), ("attribution", counts)]:
    path = P / (f + ".json")
    if path.exists():
        assert load(path) == v
    else:
        path.write_text(json.dumps(v, indent=2))
