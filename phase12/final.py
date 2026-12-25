from stats12 import *
import sys, hashlib, subprocess

sys.path.insert(0, "phase11")
from train import Net, features_long, torch, predict

if (P / "final.csv").exists():
    raise SystemExit("already scored")
subprocess.run(["sha256sum", "-c", "phase12/locked.sha256"], check=True)
old = {r["input_sha256"] for r in csv.DictReader(open("phase10/matched_manifest.csv"))}
for i in range(51000, 55096):
    with np.load(f"phase10/cache/grid/0-{i}.npz") as d:
        old.add(hashlib.sha256(d["x"].tobytes() + d["p"].tobytes()).hexdigest())
xs = []
ps = []
ys = []
manifest = []
for t in range(3):
    for i in range(870001, 870129):
        with np.load(C / f"{t}-{i}.npz") as d:
            x, p, y = d["x"], d["p"], d["y"]
        key = hashlib.sha256(x.tobytes() + p.tobytes()).hexdigest()
        assert key not in old
        if not t:
            manifest.append(dict(profile=i, input_sha256=key))
        else:
            assert key == manifest[i - 870001]["input_sha256"]
        xs.append(x)
        ps.append(p)
        ys.append(y)
assert len(set(r["input_sha256"] for r in manifest)) == 128
save("fresh_manifest.csv", manifest)
f = features_long(np.vstack(xs), np.repeat(ps, 4, 0), 128)
tag = torch.nn.functional.one_hot(torch.arange(3).repeat_interleave(512), 4).float()
x = torch.cat([f, tag[:, :, None].expand(-1, -1, 128)], 1)
y = np.vstack(ys)
ids = np.tile(np.arange(128).repeat(4), 3)
models = {}
rows = []
for steps in [7200, 30000]:
    arm = f"GRU60-{steps}"
    models[arm] = []
    for s in (11, 29, 67):
        file = C / f"pred-{steps}-{s}.npy"
        if not file.exists():
            m = Net("w60")
            state = torch.load(
                f"phase11/cache/w60-{s}-512-{steps}.pt", weights_only=False
            )
            assert state[0] == steps
            m.load_state_dict(state[1])
            m.eval()
            with file.with_suffix(".tmp").open("wb") as z:
                np.save(z, predict(m, x).numpy() * 30 - 65)
            file.with_suffix(".tmp").replace(file)
        a = stats(np.load(file), y, ids)
        models[arm].append(a)
        rows.append(dict(model=arm, seed=s, **dict(zip(keys, estimates([a])[0]))))
save("final_seeds.csv", rows)
summarize("final", models, [("GRU60-30000", "GRU60-7200")])
