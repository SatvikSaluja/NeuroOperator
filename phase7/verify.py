"""Independent checks from onset targets and saved forecasts, without model code."""

import csv, json
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent


def rows(name):
    return list(csv.DictReader((P / (name + ".csv")).open()))


cells = rows("cells")
cases = json.loads((P / "sources.json").read_text())["cases"]
assert (
    all(v["long"] == v["used"] for v in cells)
    and sum(int(v["used"]) for v in cells) == 441
)
assert len(set(v["donor"] for v in cases)) == len(cases) == 16
assert [(int(v["cell"]), v["split"]) for v in cells] == [
    (v["id"], v["split"]) for v in cases
]
truth = [
    np.load(P / "cache" / (v["cell"] + ".npz"))["y"]
    for v in cells
    if v["split"] == "test"
]
edges = np.cumsum([len(y) for y in truth])[:-1]


def count(a):
    return ((a[:, 15:-1] < 0) & (a[:, 16:] >= 0)).sum()


assert sum(map(count, truth)) == 38
for k in ["frozen", "scratch", "tune"]:
    out = []
    for seed in [11] if k == "frozen" else [11, 29, 67]:
        a = np.load(P / "cache" / f"real-{k}-{seed}.npz")["a"].astype(float)
        assert count(a) == (145 if k == "frozen" else 0)
        values = []
        for v, y in zip(np.split(a, edges), truth):
            assert v.shape == y.shape
            center = lambda z: z - z.mean(1, keepdims=True)
            norm = lambda z: np.linalg.norm(z, axis=1)
            values.append(
                [
                    (norm(v - y) / np.sqrt(v.shape[1])).mean(),
                    (norm(center(v) - center(y)) / norm(center(y))).mean(),
                ]
            )
        out.append(values)
    table = rows(("nofit" if k == "frozen" else "fitted") + "-ci")
    for metric, val in zip(["mV", "relative"], np.mean(out, (0, 1))):
        ref = next(r for r in table if r["method"] == k and r["metric"] == metric)
        np.testing.assert_allclose(val, float(ref["estimate"]), atol=1e-10)
for r in rows("partition"):
    assert abs(sum(float(v) for k, v in r.items() if k != "case") - 1) < 1e-9
for t in [
    "layer",
    "feedback",
    "drift",
    "range",
    "threshold",
    "subgroups",
    "grid-risk",
    "calibration",
    "calcium",
]:
    for r in rows(t):
        assert int(r["caught"]) + int(r["miss"]) == int(r["bad"])
        assert int(r["false_alarm"]) <= int(r["n"]) - int(r["bad"])
print("Verified donor split, neural forecasts, energy partitions and alarm counts.")
