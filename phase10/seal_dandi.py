"""Freeze human DANDI asset IDs and donor assignment from metadata only."""

import requests, json, hashlib, datetime
from pathlib import Path

P = Path("phase10")
sources = [
    ("000023", "0.210914.1900"),
    ("000109", "0.210914.1904"),
    ("000142", "0.211007.1926"),
    ("000337", "0.260917.2218"),
    ("000630", "0.230915.2257"),
    ("000636", "0.241120.0510"),
    ("002018", "0.261117.2218"),
]
prior = json.load(open("phase7/sources.json"))["cases"] + json.load(
    open("phase9/sources.json")
)
exclude = {str(r["donor"]) for r in prior}
assets = []
for did, ver in sources:
    url = f"https://api.dandiarchive.org/api/dandisets/{did}/versions/{ver}/assets/"
    page = 1
    raw = []
    while url:
        r = requests.get(
            url,
            params={"page": page, "page_size": 1000} if page == 1 else None,
            timeout=25,
        )
        r.raise_for_status()
        z = r.json()
        raw += z["results"]
        url = z.get("next")
        page += 1
    by = {}
    for a in sorted(raw, key=lambda r: r["path"]):
        donor = a["path"].split("/")[0]
        if (
            donor in exclude
            or not a["path"].lower().endswith(".nwb")
            or a["size"] > 300_000_000
        ):
            continue
        by.setdefault(donor, a)
    for donor, a in by.items():
        assets.append(
            dict(
                dandiset=did,
                version=ver,
                donor=donor,
                asset_id=a["asset_id"],
                path=a["path"],
                size=a["size"],
                url=f"https://api.dandiarchive.org/api/assets/{a['asset_id']}/download/",
            )
        )
# one asset per donor, prioritized by listed collection and first sorted path
unique = {}
for a in assets:
    unique.setdefault(a["donor"], a)
salt = "phase10-human-holdout-20261225"
rows = []
for donor, a in sorted(unique.items()):
    h = hashlib.sha256((salt + ":" + donor).encode()).hexdigest()
    b = int(h[:8], 16) % 10
    split = "train" if b < 6 else ("validation" if b < 8 else "test")
    rows.append(dict(**a, hash=h, split=split))
counts = {
    k: sum(r["split"] == k for r in rows) for k in ["train", "validation", "test"]
}
doc = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "metadata_only": True,
    "salt": salt,
    "rule": "first eight SHA256 hex digits modulo 10: 0-5 train, 6-7 validation, 8-9 test",
    "dandisets": sources,
    "prior_donors_excluded": sorted(exclude),
    "nwb_files_fetched": 0,
    "counts": counts,
    "records": rows,
}
(P / "DANDI_DONORS.json").write_text(json.dumps(doc, indent=2) + "\n")
print(counts, "total", len(rows))
