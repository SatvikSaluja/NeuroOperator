from fetch9 import P, json, fetch, guard, concurrent

guard()
seen = {
    r["path"].split("/")[0]
    for name in ["assets", "assets2"]
    for r in json.load(open(P / (name + ".json")))["results"]
}
out = P / "temperature.json"
rows = []
for name in ["temperature1", "temperature2"]:
    for r in json.load(open(P / (name + ".json")))["results"]:
        donor = r["path"].split("/")[0]
        if donor in seen:
            continue
        seen.add(donor)
        rows.append(
            dict(
                group="DANDI35",
                donor=donor,
                cell=r["asset_id"],
                path=r["path"],
                url="https://api.dandiarchive.org/api/assets/"
                + r["asset_id"]
                + "/download/",
            )
        )
if out.exists():
    rows = json.load(open(out))
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    results = list(pool.map(fetch, [r for r in rows if "error" not in r]))
results += [r for r in rows if "error" in r]
if out.exists():
    assert results == rows
else:
    out.write_text(json.dumps(results, indent=2))
print(len(results), sum("error" in r for r in results))
