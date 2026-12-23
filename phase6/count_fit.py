from base import cfg, load
from feedback_train import optimize

for a in ("count", "uniform"):
    d = load(a)
    for seed in cfg["seeds"]:
        optimize(seed, d, [(a, d["x"], d["y"])])
