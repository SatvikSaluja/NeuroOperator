from pathlib import Path

# Load phase 18 alias expansion without running its enrollment loop.
from selection import seen, norm, ids, load, r, json


def expand(block):
    while True:
        n = len(block)
        for a in r:
            if ids(a) & block:
                block.update(ids(a))
        if len(block) == n:
            return block


for z in load("phase18/panel.json"):
    seen.update(norm(z[k]) for k in ["cell", "donor"])
expand(seen)
human = [z for z in r if z["donor__species"] == "Homo Sapiens"]
prior = expand({norm(z["donor"]) for z in load("phase10/DANDI_DONORS.json")["records"]})
historic = {
    int(z["cell"]): z
    for z in load("phase9/sources.json")
    if z["group"].startswith("human")
}
out = []
for layer, morph in [("5", "spiny"), ("5", "aspiny"), ("2/3", "spiny")]:
    n = 0
    for a in r:
        if (
            a["donor__species"] != "Mus musculus"
            or a["structure__layer"] != layer
            or a["tag__dendrite_type"] != morph
            or not a["donor__id"]
            or not a["erwkf__id"]
            or ids(a) & seen
        ):
            continue
        out.append(
            dict(
                cell=a["specimen__id"],
                donor=a["donor__id"],
                file=a["erwkf__id"],
                stratum=layer + "_" + morph,
            )
        )
        seen.update(ids(a))
        n += 1
        if n == 40:
            break
    expand(seen)
audit = dict(
    available=len({a["donor__id"] for a in human}),
    unexposed=len({a["donor__id"] for a in human if not ids(a) & seen}),
    historical=[
        historic[a["specimen__id"]]
        for a in human
        if a["specimen__id"] in historic and not ids(a) & prior
    ],
)
print(len(out), audit["available"], audit["unexposed"], len(audit["historical"]))
for name, value in [("shift_panel", out), ("human_audit", audit)]:
    dest = Path("phase18/" + name + ".json")
    if dest.exists():
        assert load(dest) == value
    else:
        dest.write_text(json.dumps(value, indent=2))
