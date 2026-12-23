from common import R, np, Net, seeds, torch, features, write
from screen import archive, result

d = archive("cells-v1", "threshold", 16)
rows = []
for arm in ["frozen", "random", "target"]:
    nets = []
    for s in seeds:
        m = Net("gru", 24)
        m.load_state_dict(
            torch.load(R / f"threshold-v2/models/0-{arm}-{s}.pt", weights_only=True)[
                "state"
            ]
            if arm != "frozen"
            else torch.load(R / f"long-v2/models/0-{s}-9216.pt", weights_only=True)[
                "weights"
            ]
        )
        nets.append(m.eval())
    for j, name in enumerate(["65", "98", "102", "150", "high"]):
        x = np.zeros((16, 3, 128))
        x[:, 0, 12:112] = d["levels"][:, j, 0, None]
        with torch.no_grad():
            a = np.stack([m(features(x, d["p"][:, 0])).numpy() * 30 - 65 for m in nets])
        rows.append(result(arm + name, a, d["y"][:, j, 0]))
write("threshold", rows)
