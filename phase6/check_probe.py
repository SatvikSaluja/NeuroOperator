from morph_fit import inputs, constants, file, build
from base import load, cfg, np, root
import torch

stats = constants(load("train"))
d = load("test")
y = d["y"]
with torch.no_grad(), (root / "check-v1/probes.csv").open("w") as out:
    print("arm,seed,intact,masked", file=out)
    for arm in ("physical", "probe"):
        for seed in cfg["seeds"]:
            m = build()
            m.load_state_dict(torch.load(file(arm, seed), weights_only=True)["weights"])
            x = inputs(d, arm, stats[arm])

            def error():
                a = m.eval()(x).numpy().reshape(y.shape) * 30 - 65
                return np.sqrt(np.mean((a - y) ** 2, -1)).mean()

            before = error()
            x[:, 4:] = 0
            print(arm, seed, before, error(), sep=",", file=out)
