import csv
import json
import unittest

import numpy as np
from eval2 import configs, seeds
from events import events
from study import encode, out, predict, read, root, sizes


class PhaseII(unittest.TestCase):
    def test_features(self):
        p, _y = read("test")
        e = np.stack([events(v) for v in p])
        for i in range(64):
            np.testing.assert_array_equal(
                e[i], np.load(root / f"sim/test_{i}.npz")["e"]
            )
        other = p.copy()
        other[:, 4] += 7
        for k in ["pop", "radius", "arrival", "cell"]:
            np.testing.assert_array_equal(encode(p, k, e=e), encode(other, k, e=e))
        np.testing.assert_array_equal(encode(p, "nom"), encode(other, "nom"))

    def test_swaps(self):
        p, y = read("test")
        for src, kind in [("perm", "pop"), ("radius", "radius"), ("radius", "arrival")]:
            alt = np.stack(
                [np.load(root / f"sim/{src}_{i}.npz")["e"] for i in range(64)]
            )
            np.testing.assert_allclose(
                encode(p, kind), encode(p, kind, e=alt), atol=5e-7
            )
            self.assertGreater(np.linalg.norm(read(src, 64)[1] - y), 1.0e-6)

    def test_archive(self):
        count = 0
        for stage in [
            "train",
            "pilot",
            "hold",
            "common",
            "replay",
            "mixed",
            "intervene",
            "replicate",
        ]:
            for k, i, p, seed in json.loads((root / f"{stage}.json").read_text()):
                with np.load(root / f"sim/{k}_{i}.npz") as f:
                    np.testing.assert_array_equal(f["p"], p)
                    self.assertTrue(np.isfinite(f["y"]).all())
                    self.assertEqual(f["y"].shape, (2, 321))
                    count += 1
        self.assertEqual(count, 2198)

    def test_split(self):
        seen = set()
        schedules = set()
        for k in [
            "train",
            "val",
            "grow",
            "valid",
            "test",
            "cal",
            "fresh",
            "high",
            "late",
            "double",
        ] + ["repeat" + str(i) for i in range(7)]:
            for row in read(k, None if k in sizes else (64 if k == "fresh" else 32))[0]:
                if not k.startswith("repeat"):
                    self.assertNotIn(tuple(row[:4]), schedules)
                    schedules.add(tuple(row[:4]))
                for start, length in [(0, 24), (500, 21)] + (
                    [(1000, 24)] if row[-1] else []
                ):
                    shifts = set(
                        range(int(row[4]) + start, int(row[4]) + start + length)
                    )
                    self.assertFalse(shifts & seen)
                    seen.update(shifts)
        for i in range(7):
            np.testing.assert_array_equal(
                read("repeat" + str(i), 32)[0][:, :4], read("test", 32)[0][:, :4]
            )

    def test_score(self):
        y = np.load(out / "predictions.npz")
        case = read("test", 1)[0]
        np.testing.assert_allclose(
            predict(configs["B"], case, seeds), y["B_test"][:, :1], atol=1e-8
        )
        # Independently compute relative errors from archived arrays.
        with (out / "scores.csv").open() as f:
            for row in csv.DictReader(f):
                task = row["model"]
                if task not in configs or row["split"] != "test":
                    continue
                pred = y[task + "_test"].mean(0).sum(1)
                z = y["truth_" + ("A" if task == "A" else "") + "test"].sum(1)
                self.assertAlmostEqual(
                    float(row["rel"]),
                    np.sqrt(((pred - z) ** 2).sum(1) / (z * z).sum(1)).mean(),
                )

    def test_invariant(self):
        _theta, y = read("grid0")
        self.assertLess(np.ptp(y[:, 0].reshape(8, 8, 160), axis=1).max(), 1e-12)
        self.assertGreater(np.ptp(y[:, 1].reshape(8, 8, 160), axis=1).max(), 1.0e-5)
        with np.load(out / "posterior.npz") as f:
            for k in ("hnn", "B", "C", "A"):
                np.testing.assert_allclose(f[k].sum(1), 1)


if __name__ == "__main__":
    unittest.main()
