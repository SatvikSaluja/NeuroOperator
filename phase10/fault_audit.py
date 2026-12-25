"""Same-task recipe rescore plus explicit non-comparable fault dispositions."""

import csv
import sys
from pathlib import Path
import numpy as np
import torch

sys.path[:0] = ["phase6", "phase7", "phase8", "phase9"]
from cell import load, forward
from shared import features, metrics, seeds


def write(name, rows):
    with (Path("phase10") / name).open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


old = {
    s: torch.load(f"phase8/cache/depth-512-{s}-2400.pt", weights_only=True)["state"]
    for s in seeds
}
new = torch.load("phase9/cosine.pt", weights_only=True)
models = {"constant2400": old, "cosine7200": new}
rows = []


def assess(fault, x, p, y, labels):
    for arm, states in models.items():
        for seed, state in states.items():
            m = load("adapt", seed, True).eval()
            m.load_state_dict(state)
            with torch.no_grad():
                v = (
                    forward(m, "adapt", (features(x, p), None, None, None))[0].numpy()
                    * 30
                    - 65
                )
            for j, label in enumerate(labels):
                a = v[j :: len(labels)] if len(labels) > 1 else v
                z = y[j :: len(labels)] if len(labels) > 1 else y
                e = a - z
                for tol in ("F1", "F05"):
                    r = metrics(a, z)
                    rows.append(
                        dict(
                            fault=fault,
                            arm=arm,
                            seed=seed,
                            stratum=label,
                            mV=r["mV"],
                            relative=r["relative"],
                            F1=r[tol],
                            tolerance_ms=1 if tol == "F1" else 0.5,
                        )
                    )


# Input family comparison on the locked Phase 9 endpoint is same task and model.
for r in csv.DictReader(open("phase9/long_scores.csv")):
    if r["arm"] in ("constant-2400", "cosine-7200"):
        rows.append(
            dict(
                fault="input-family",
                arm=r["arm"],
                seed=r["seed"],
                stratum=r["drive"],
                mV=r["mV"],
                relative=r["relative"],
                F1=r["F1"],
                tolerance_ms=1,
            )
        )

# Historical threshold and extrapolation trajectories, retrospective and exploratory.
for name, n, labels in [
    ("threshold", 16, ["65", "98", "102", "150", "high"]),
    ("novel", 96, ["outside"]),
]:
    ds = [np.load(f"phase6/cells-v1/data/{name}-{i:04}.npz") for i in range(n)]
    if name == "threshold":
        p = np.stack([d["p"][0] for d in ds])
        amp = np.stack([d["levels"][:, 0] for d in ds])
        y = np.stack([d["y"][:, 0, :] for d in ds])
        x = np.zeros((n * 5, 3, 128))
        x[:, 0, 12:112] = amp.reshape(-1, 1)
        assess("threshold", x, np.repeat(p, 5, 0), y.reshape(-1, 128), labels)
    else:
        x = np.stack([d["x"][0] for d in ds])
        p = np.stack([d["p"][0] for d in ds])
        y = np.stack([d["y"][0] for d in ds])
        for arm, states in models.items():
            for seed, state in states.items():
                m = load("adapt", seed, True).eval()
                m.load_state_dict(state)
                with torch.no_grad():
                    v = (
                        forward(m, "adapt", (features(x, p), None, None, None))[
                            0
                        ].numpy()
                        * 30
                        - 65
                    )
                r = metrics(v, y)
                rows.append(
                    dict(
                        fault="extrapolation",
                        arm=arm,
                        seed=seed,
                        stratum="outside",
                        mV=r["mV"],
                        relative=r["relative"],
                        F1=r["F1"],
                        tolerance_ms=1,
                    )
                )
write("fault_rescore.csv", rows)
disposition = [
    dict(
        fault="coupling",
        old="16-cell ring, gain 1x→4x",
        new="not run",
        reason="single-cell cosine model cannot represent coupled rollout; task mismatch",
    ),
    dict(
        fault="horizon",
        old="16-cell continuous rollout to 256ms",
        new="pending independent horizon study",
        reason="single-cell adaptation is not the ring architecture",
    ),
    dict(
        fault="threshold",
        old="same isolated L5 simulator and 16 profiles",
        new="same saved threshold profiles scored with cosine checkpoints",
        reason="retrospective historical cohort, exploratory",
    ),
    dict(
        fault="extrapolation",
        old="96 profiles outside one conductance box",
        new="same saved profiles, three seeds",
        reason="retrospective historical cohort, exploratory",
    ),
    dict(
        fault="input-family",
        old="Phase 9 2400-update scores",
        new="same test cohort, 7200-update cosine",
        reason="same-task paired recipe comparison",
    ),
]
write("fault_disposition.csv", disposition)
