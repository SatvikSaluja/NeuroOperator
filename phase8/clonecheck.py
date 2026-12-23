from pathlib import Path
import hashlib, json, csv, torch, subprocess

P = Path("phase8")
f = P / "cache/fresh"
assert (
    subprocess.check_output(
        ["git", "-C", f, "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    == "f5cc3ff"
)
r = f / "phase7/cache/repro/phase7"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for v in json.load(open(f / "phase7/sources.json"))["cases"]:
    assert sha(r / "cache" / f"{v['id']}.nwb") == v["sha256"]
for model in ["scratch", "tune"]:
    for s in (11, 29, 67):
        state = torch.load(r / "cache" / f"real-{model}-{s}-v2.pt", weights_only=True)
        assert state["step"] == 300
with (P / "clone.csv").open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["name", "sha256", "identical"])
    for row in (f / "phase7/verified.sha256").read_text().splitlines():
        ref, k = row.split()
        h = sha(r / k)
        w.writerow([k, h, h == ref])
        assert ref == h
