"""Contract checks with a toy linear fixture. No study data."""

import tempfile
from pathlib import Path
import numpy as np
import hnn_feedback as h


def test_linear():
    rng = np.random.default_rng(1)
    a = np.full(10, 0.5)
    J = rng.normal(size=(128, 10))
    t = rng.normal(size=128)
    first, best, _, losses = h.fit(a, np.zeros(128), J, t, lambda p: J @ (p - a))
    direct = np.linalg.solve(J.T @ J + 1600 * np.eye(10), J.T @ t)
    np.testing.assert_allclose(first - a, direct, atol=1e-10)
    np.testing.assert_allclose(best, first, atol=1e-10)
    assert len(losses) == 4


def test_paths():
    import csv

    rng = np.random.default_rng(2)
    library = rng.normal(size=(130, 128, 10))

    class MockCell:
        def solve(self, p, x):
            return np.einsum("btd,d->bt", library[x[:, 0].astype(int)], p)

    cell = MockCell()
    x = np.arange(130)[:, None]
    a, b = h.params("hnn", 192)
    F = h.info("hnn", library)
    old = h.C, h.drives
    try:
        with tempfile.TemporaryDirectory() as folder:
            h.C = Path(folder)
            h.drives = lambda n: x
            np.savez(
                h.C / "hnn-192.npz",
                F=F,
                J=library,
                y=cell.solve(a, x),
                truth=cell.solve(b, x),
            )
            h.run(
                192, cell, rng.random((64, 10)), np.stack([F[:33]] * 64), [1, 2, 3, 4]
            )
            with (h.C / "closed-192.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 18 and len({r["arm"] for r in rows}) == 9
            assert rows[0]["ids"] == rows[2]["ids"]
            assert all(len(set(row["ids"].split())) == 5 for row in rows)
            assert int(rows[0]["actual_fit_traces"]) <= 540
    finally:
        h.C, h.drives = old


if __name__ == "__main__":
    test_linear()
    test_paths()
    print("Linear and full-path fixtures passed")
