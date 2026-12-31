import json, hashlib, re
from pathlib import Path


def load(p):
    return json.load(open(p))


def norm(x):
    return re.sub("[^a-z0-9]", "", str(x).lower().removeprefix("sub-"))


r = sorted(
    load("phase6/stress-v1/data/allen.json")["msg"], key=lambda z: z["specimen__id"]
)
seen = {"486940963"}
for z in (
    load("phase7/sources.json")["cases"]
    + load("phase9/sources.json")
    + load("phase9/temperature.json")
    + load("phase10/DANDI_DONORS.json")["records"]
):
    seen.update(norm(z.get(k, "")) for k in ["id", "cell", "donor"])


def ids(a):
    return {
        norm(a[k])
        for k in ("donor__id", "specimen__id", "specimen__name", "donor__name")
    } - {""}


for f in ["panel", "cells"]:
    for z in load("phase14/fitting/" + f + ".json"):
        seen.update(norm(z[k]) for k in ["cell", "donor"])
for z in load("phase15/panel.json") + load("phase16/panel.json"):
    seen.update(norm(z[k]) for k in ["cell", "donor"])
n = -1
while len(seen) != n:
    n = len(seen)
    for a in r:
        if ids(a) & seen:
            seen.update(ids(a))
if __name__ == "__main__":
    out = []
    for a in r:
        if len(out) == 100:
            break
        if (
            a["donor__species"] == "Mus musculus"
            and a["structure__layer"] == "5"
            and a["donor__id"]
            and a["erwkf__id"]
            and a["tag__dendrite_type"] == "spiny"
            and not ids(a) & seen
        ):
            out.append(
                dict(cell=a["specimen__id"], donor=a["donor__id"], file=a["erwkf__id"])
            )
            seen.update(ids(a))
    print(len(out))
    if Path("phase18/panel.json").exists():
        assert load("phase18/panel.json") == out
    else:
        json.dump(out, open("phase18/panel.json", "w"), indent=2)
