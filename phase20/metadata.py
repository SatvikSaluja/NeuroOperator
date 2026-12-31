import sys, h5py

sys.path.insert(0, "phase19")
from reserve import *

sys.path.insert(0, "phase18")
from common18 import guard, write

out = Path("phase20")
rows = []
for r in load(P / "external_manifest.json"):
    if not r["eligible"]:
        continue
    guard()
    with h5py.File(C / "external" / (r["subject"] + ".nwb")) as f:
        assert "sub-" + f["general/subject/subject_id"][()].decode() == r["subject"]
        for k, u in f["stimulus/presentation"].items():
            v = f["acquisition/" + k.replace("Stim_", "Vm_")]
            rec = dict(
                subject=r["subject"],
                asset=r["asset"],
                sweep=k,
                description=v.attrs.get("description"),
            )
            for name, z in [("current", u), ("voltage", v)]:
                for field in ["unit", "conversion", "offset"]:
                    rec[name + "_" + field] = z["data"].attrs.get(
                        field, 0 if field == "offset" else None
                    )
                rec[name + "_hz"] = z["starting_time"].attrs["rate"]
            rows.append(rec)
write(out / "metadata.csv", rows)
for panel in ["external", "replication"]:
    for r in load(P / (panel + ".json")):
        used.update([key(r["asset"]), key(r["subject"])])
assets = load(C / "000293-assets.json")
assert not assets["next"]
cand = []
for r in assets["results"]:
    s = r["path"].split("/")[0]
    if r["path"].endswith(".nwb") and not {key(s), key(r["asset_id"])} & used:
        cand.append(
            dict(
                subject=s,
                asset=r["asset_id"],
                version=load(C / "000293-info.json")["version"],
                status="metadata only, pending identity and protocol verification",
            )
        )
(out / "reserved.json").write_text(json.dumps(cand, indent=2))
print(len(rows), len(cand))
