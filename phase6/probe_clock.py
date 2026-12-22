"""Probe amortization, warm single-query timings, same synthetic test cells."""

import csv
import math
import time

from base import load, np, run
from morph_fit import build, constants, file, inputs, torch

d = load("test")
stats = constants(load("train"))["probe"]
m = build()
m.load_state_dict(torch.load(file("probe", 11), weights_only=True)["weights"])
m.eval()
out = []
with torch.no_grad():
    for j in range(len(d["scale"])):
        costs = []
        for i in [-1, *range(d["x"].shape[1])]:
            one = {
                "probe": d["probe"][j : j + 1],
                "x": d["x"][j : j + 1, max(i, 0) : max(i, 0) + 1],
            }
            t = time.perf_counter()
            y = 30 * m(inputs(one, "probe", stats)).numpy() - 65
            c = time.perf_counter() - t
            assert np.isfinite(y).all()
            if i >= 0:
                costs.append(c)
        out.append([j, d["probe_cost"][j], d["cost"][j].mean(), np.mean(costs)])
with open(run / "probe_clock.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["identity", "setup_s", "sim_s", "gru_s"])
    w.writerows(out)
_, setup, sim, gru = np.mean(out, 0)
print(setup, sim, gru, math.ceil(setup / (sim - gru)) if sim > gru else "never")
