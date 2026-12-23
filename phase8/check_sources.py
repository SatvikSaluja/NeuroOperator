"""Record budget, identity and checkpoint evidence without reusing training code."""

from pathlib import Path
import torch, json, subprocess
from hashlib import sha256

P = Path("phase8")
a = Path("phase7/cache")
b = P / "cache/fresh/phase7/cache/repro/phase7/cache"
out = []
for arm in ["tune", "scratch"]:
    for s in (11, 29, 67):
        f = f"real-{arm}-{s}-v2.pt"
        l, r = [torch.load(path / f, weights_only=True) for path in (a, b)]
        assert l["step"] == r["step"] == 300
        assert all(torch.equal(x, r["net"][k]) for k, x in l["net"].items())
        assert all(g["lr"] == 0.002 for g in l["opt"]["param_groups"])
        out.append(
            dict(
                model=arm,
                seed=s,
                updates=l["step"],
                lr=l["opt"]["param_groups"][0]["lr"],
                exact_replay=True,
                parameters=sum(x.numel() for x in l["net"].values()),
            )
        )


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


assert "300 Adam updates" in git("show", "9eefe58:phase7/PLAN.md")
assert git("rev-list", "--ancestry-path", "9eefe58..af7dfc3")
assert git("rev-list", "--ancestry-path", "0e33061..af7dfc3")
for v in json.load(open("phase7/sources.json"))["cases"]:
    assert sha256((b / f"{v['id']}.nwb").read_bytes()).hexdigest() == v["sha256"]
(P / "budgets.json").write_text(json.dumps(out, indent=2) + "\n")
