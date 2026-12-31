from pathlib import Path
import json, hashlib, re

P = Path("phase19")
C = P / "cache"


def load(path):
    return json.load(open(path))


def key(x):
    return re.sub("[^a-z0-9]", "", str(x).lower().removeprefix("sub-"))


used = set()
for name in [
    "phase10/DANDI_DONORS.json",
    "phase9/sources.json",
    "phase9/temperature.json",
    "phase7/sources.json",
    "phase14/human_donors.json",
    "phase18/historical_sources.json",
]:
    a = load(name)
    if type(a) == dict:
        a = a.get("records", a.get("cases"))
    for r in a:
        used.update(key(r.get(k, "")) for k in ["donor", "asset_id", "cell", "id"])
for x in load("phase6/stress-v1/data/allen.json")["msg"]:
    if x["donor__species"] == "Homo Sapiens":
        used.update(
            key(x[k])
            for k in ["donor__id", "donor__name", "specimen__name", "specimen__id"]
        )
z = load(C / "001281-assets.json")
assert not z["next"]
subjects = {}
blocked = []
for r in sorted(z["results"], key=lambda r: r["path"]):
    if not r["path"].endswith(".nwb"):
        continue
    s = r["path"].split("/")[0]
    if key(s) in used or key(r["asset_id"]) in used:
        blocked.append(s)
        continue
    subjects.setdefault(s, r)
panel = []
for j, s in enumerate(
    sorted(subjects, key=lambda x: hashlib.sha256(("phase19/" + x).encode()).digest())
):
    v = subjects[s]
    panel.append(
        dict(
            subject=s,
            asset=v["asset_id"],
            path=v["path"],
            size=v["size"],
            role="protocol" if j < 3 else "external",
        )
    )
print(len(panel), len(blocked), sum(x["size"] for x in panel))
path = P / "external.json"
if path.exists():
    assert load(path) == panel
else:
    path.write_text(json.dumps(panel, indent=2))
