"""Recalculate primary effect and check causal prefixes from saved arrays only."""

from pathlib import Path
import numpy as np

root = Path(__file__).parent / "check-v1"


def get(name):
    return np.stack(
        [np.load(root / f"data/{name}16-{i:04}.npz")["sparse"] for i in range(24)]
    )


def pred(g, k, s):
    return np.load(root / f"models/{g}-{k}-online-{s}.npz")["a"]


for i, y in enumerate(get("shallow")):
    np.testing.assert_array_equal(
        y, np.load(root / f"data/duration16-{i:04}.npz")["weak"][:, :128]
    )


def effect(g):
    errors = []
    for k in ("ring", "rewired", "sparse"):
        b = np.stack([np.load(root / f"data/{g}16-{i:04}.npz")[k] for i in range(24)])
        for s in [11, 29, 67]:
            if k == "sparse" and g == "shallow":
                np.testing.assert_allclose(
                    pred(g, k, s),
                    pred("duration", "weak", s)[..., :128],
                    atol=1e-6,
                    rtol=0,
                )
            errors.append(
                np.linalg.norm((b - pred(g, k, s))[:, ::2], axis=-1) / np.sqrt(128)
            )
    return np.mean(errors)


delta = effect("deep") - effect("shallow")
np.testing.assert_allclose(delta, np.loadtxt(root / "primary.csv", delimiter=",")[0])
print("Prefixes matched. E delta", delta)
