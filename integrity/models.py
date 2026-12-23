"""Test archived weights, split lineage, input isolation and causality."""

import sys, csv, zipfile, io
from pathlib import Path

sys.path[:0] = ["phase8", "phase9"]
from cell import load, forward
from shared import C, features, np, torch, check

sys.path.insert(0, "phase9")
from evaluate import responses


def read(model):
    return torch.load(model, weights_only=True)


def same(a, b):
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def original(file, member):
    with zipfile.ZipFile(file) as z:
        return read(io.BytesIO(z.read(member)))


def cohort(prefix):
    records = []
    for j in range(448, 576):
        with np.load(C / f"{prefix}{j}.npz") as f:
            records.append((f["x"], f["p"], f["y"]))
    x, p, y = map(np.stack, zip(*records))
    return np.vstack(x), p.repeat(4, 0), np.vstack(y)


rows = []
for arm, archive in [
    ("constant-2400", "phase8/l5_weights.pt"),
    ("constant-7200", "phase9/constant.pt"),
    ("cosine-7200", "phase9/cosine.pt"),
]:
    states = read(archive)
    assert set(states) == {11, 29, 67}
    for s, state in states.items():
        check()
        name = f"phase8/cache/depth-512-{s}-2400.pt"
        if arm.endswith("2400"):
            same(state, original("phase9/initial.zip", name)["state"])
            same(state, read(name)["state"])
        else:
            same(state, read(C / f"long9-{arm.split('-')[0]}-{s}-7200.pt")["state"])
        net = load("adapt", s, True).eval()
        net.load_state_dict(state)

        def pred(x, p, decoy):
            with torch.no_grad():
                return (
                    forward(net, "adapt", (features(x, p), decoy, decoy, decoy))[
                        0
                    ].numpy()
                    * 30
                    - 65
                )

        for cohort_name in ["long9", "depth"] if arm.endswith("2400") else ["long9"]:
            x, p, y = cohort(cohort_name)
            v = pred(x, p, None)
            tag = arm if cohort_name == "long9" else "512-2400"
            with np.load(C / f"pred-{tag}-{s}.npz") as d:
                np.testing.assert_array_equal(y, d["y"])
                err = float(abs(v - d["v"]).max())
                assert err <= 1e-5
            np.testing.assert_array_equal(
                v, pred(x, p, torch.full(y.shape, float("nan")))
            )
            peak = 0
            for cut in (16, 32, 64, 96, 127):
                pert = x.copy()
                pert[:, :, cut:] += np.array([0.25, 0.01, 0.01])[None, :, None]
                u = pred(pert, p, None)
                assert np.isfinite(u).all() and np.any(u[:, cut:] != v[:, cut:])
                peak = max(peak, float(abs(u[:, :cut] - v[:, :cut]).max()))
            assert peak <= 1e-5

            # Zero-shot external path gets a voltage argument only for comparator baselines.
            def external(z):
                return next(
                    u
                    for method, seed, u in responses(x[:, 0], z, {s: state})
                    if method == "frozen"
                )

            np.testing.assert_array_equal(external(y), external(np.zeros_like(y)))
            rows.append(
                dict(
                    model=arm,
                    cohort=cohort_name,
                    seed=s,
                    traces=len(y),
                    prediction_difference_mV=err,
                    prefix_difference_mV=peak,
                    masked_target="pass",
                    external_target_swap="pass",
                )
            )
with open("integrity/models.csv", "w") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
