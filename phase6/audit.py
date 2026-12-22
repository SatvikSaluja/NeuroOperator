"""Check the released cohort, causal paths and checkpoint completeness."""

import csv
import hashlib

import torch
from base import T, cfg, data, np, path, run, stimulus
from fit import plan, restore


def main():
    hashes = set()
    with (run / "manifest.csv").open("w") as w:
        out = csv.writer(w, lineterminator="\n")
        out.writerow(["group", "case", "sha256"])
        for f in sorted(data.glob("*.npz")):
            group, i = f.stem.split("-")
            out.writerow([group, int(i), hashlib.sha256(f.read_bytes()).hexdigest()])
            with np.load(f) as z:
                assert all(np.isfinite(z[k]).all() for k in z), f
                if group in cfg["splits"]:
                    for j in [0, 1]:
                        x, p, st = stimulus(group, int(i), j)
                        np.testing.assert_array_equal(x, z["x"][j])
                        np.testing.assert_array_equal(p, z["p"][j])
                        assert tuple(p) not in hashes
                        hashes.add(tuple(p))
                if group in ["clock20", "clock80", "layer5", "four"]:
                    with np.load(
                        path("pair" if group == "four" else "test", int(i))
                    ) as v:
                        for k in ("x", "p"):
                            np.testing.assert_array_equal(v[k], z[k][:2])
                        if group == "four":
                            np.testing.assert_allclose(
                                v["y"], z["y"][:2], atol=1e-8, rtol=0
                            )
                        if group == "layer5":
                            np.testing.assert_array_equal(v["y"][1], z["y"][1])
    assert len(hashes) == 2 * sum(cfg["splits"].values())
    torch.manual_seed(0)
    with torch.no_grad():
        for q in plan():
            m = restore(q)
            if q[1] in ("tcn", "gru"):
                x = torch.randn(3, 8, T)
                y = m(x)
                x[:, :, 38:] = torch.randn_like(x[:, :, 38:])
                torch.testing.assert_close(y[:, :38], m(x)[:, :38], atol=1e-5, rtol=0)
    print(
        "Verified",
        len(hashes),
        "cell configurations and",
        len(list(plan())),
        "checkpoints",
    )


if __name__ == "__main__":
    main()
