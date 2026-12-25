import sys, os

sys.path.insert(0, "phase11")
import human as h
from cell import Net
from stats12 import *

assert len(h.train) == 84 and len(h.val) == 22
seeds = (11, 29, 67)
if "PART" in os.environ:
    h.C = C
    s = seeds[int(os.environ["PART"])]
    h.torch.set_num_threads(1)

    def fresh(arm, seed, init):
        model = Net("gru", 24)
        h.torch.manual_seed(seed + d * 1000 + 1600)
        for module in model.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        return model

    h.load = fresh
    for d in range(5):
        h.run(16, d, s, "proxy")
else:
    _, _, y, _ = h.stack(list(h.val.values()), 1)
    ids = np.repeat(np.arange(22), [len(z[0]) for z in h.val.values()])
    models = {}
    for arm, folder in [("pretrained", h.C), ("scratch", C)]:
        models[arm] = []
        for d in range(5):
            for s in seeds:
                with np.load(folder / f"human-proxy-16-{d}-{s}.npz") as z:
                    models[arm].append(stats(z["v"], y, ids))
    summarize("normalized", models, [("pretrained", "scratch")])
