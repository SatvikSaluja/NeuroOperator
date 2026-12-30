"""Check disjoint worker files and verify derivatives against stored partial solves."""

import sys
import numpy as np
from library import C, guard


def inspect(folder, domain, verify_parts):
    ids = sorted(int(p.stem.split("-")[1]) for p in folder.glob("hnn-*.npz"))
    assert all(0 <= i < 384 for i in ids)
    slots = {
        "lenovo": range(4),
        "i3": range(4, 12),
        "i5": range(12, 20),
        "all": range(20),
    }[domain]
    selected = [i for i in ids if i % 20 in slots]
    if domain in ("i3", "i5"):
        assert len(selected) == len(ids)
    checked = 0
    for i in selected:
        guard()
        with np.load(folder / f"hnn-{i}.npz") as f:
            assert f["J"].shape == (130, 128, 10)
            assert f["truth"].shape == f["y"].shape == (130, 128)
            assert f["F"].shape == (130, 10, 10)
            for k in ["y", "truth", "J", "F"]:
                assert np.isfinite(f[k]).all()
            J = f["J"]
            np.testing.assert_allclose(
                f["F"], J.transpose(0, 2, 1) @ J, rtol=1e-10, atol=1e-7
            )
            if verify_parts:

                def partial(j):
                    with np.load(folder / f"part{i}-{j}.npz") as z:
                        return z["y"]

                for k in range(10):
                    np.testing.assert_allclose(
                        (partial(k + 2) - partial(k + 12)) / 0.002,
                        J[:, :, k],
                        atol=1e-9,
                        rtol=1e-9,
                    )
                np.testing.assert_array_equal(partial(0), f["y"])
                np.testing.assert_array_equal(partial(1), f["truth"])
                checked += 22
    print(domain, len(selected), "complete", checked, "partial arrays verified")
    return selected


if __name__ == "__main__":
    domain = sys.argv[1]
    ids = inspect(C, domain, domain != "all")
    if domain == "all":
        assert ids == list(range(384))
