"""Recalculate schedule-level contrasts, perturbations and cache manifest."""

import csv
import hashlib

from grid_eval import write
from grid_fit import arms, build, collect, encode, file, key, np, root, seeds, torch


@torch.no_grad()
def forecasts(ids, n, v):
    if not v:
        d = collect(ids, [n])
    else:
        xs = []
        for i in ids:
            with (
                np.load(file(i, n, "ref-" + v)) as r,
                np.load(file(i, n, "fast-" + v)) as a,
            ):
                np.testing.assert_array_equal(a["p"], r["p"])
                xs.append((r["p"][:4], r["y"], a["q"], a["f"]))
        d = {k: np.stack(rows) for k, rows in zip(["p", "y", "q", "f"], zip(*xs))}
        d["n"] = np.full(len(ids), n)
    pred = {
        k: d[z][None] for k, z in [("reference", "y"), ("Q2", "q"), ("F20Scaled", "f")]
    }
    for a in arms:
        x, b = encode(d, a)
        corrected = []
        for s in seeds:
            m = build()
            m.load_state_dict(torch.load(key(a, s), weights_only=True)["state"])
            corrected.append(d["q"] + (m.eval()(x) * b).numpy())
        pred[a] = np.stack(corrected)
    return {k: v.sum(2) for k, v in pred.items()}


def audit():
    rows = []
    for n in [40, 320]:
        base = forecasts(range(120, 128), n, "")
        for effect in ["swap", "E", "I"]:
            plus = forecasts(
                range(120, 128), n, effect if effect == "swap" else effect + "plus"
            )
            minus = (
                base
                if effect == "swap"
                else forecasts(range(120, 128), n, effect + "minus")
            )
            diff = {
                k: (plus[k] - minus[k]) / (1 if effect == "swap" else 0.08)
                for k in base
            }
            y = diff.pop("reference")
            mag = np.linalg.norm(y)
            for name, val in diff.items():
                norm = lambda x: np.sqrt(np.sum(x**2, axis=(1, 2)))
                rows.append(
                    dict(
                        steps=n,
                        effect=effect,
                        model=name,
                        reference_rms=np.sqrt(np.mean(y * y)),
                        relative=(norm(val - y) / mag).mean(),
                        ratio=(norm(val) / mag).mean(),
                    )
                )
    write("effects", rows)
    pred = forecasts(range(120, 184), 320, "")
    y = pred["reference"]

    def score(k):
        return np.sqrt(
            np.sum((pred[k] - y) ** 2, axis=-1) / np.sum(y * y, axis=-1)
        ).mean(0)

    gap = score("clock") - score("F20Scaled")
    with (root / "paired.csv").open() as f:
        (r,) = [r for r in csv.DictReader(f) if r["primary"] == "1"]
    np.testing.assert_allclose(float(r["delta"]), gap.mean(), atol=1e-10)
    with (root / "cases.csv").open() as f:
        q = [
            float(z["clock"]) - float(z["F20Scaled"])
            for z in csv.DictReader(f)
            if z["grid"] == "320"
        ]
    np.testing.assert_allclose(q, gap, atol=1e-10)
    paths = sorted((root / "data").glob("*.npz")) + sorted(
        (root / "models").glob("*.pt")
    )
    paths.append(root / "models" / "linear.npz")
    (root / "cache.sha256").write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest()
            + "  "
            + str(p.relative_to(root))
            + "\n"
            for p in paths
        )
    )
    print("recomputed contrast", gap.mean(), "files", len(paths))


if __name__ == "__main__":
    audit()
