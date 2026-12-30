import unittest
from evaluate import *
from allen import pick


class Verify(unittest.TestCase):
    def test_regret(self):
        r = np.random.default_rng(33)
        for _ in range(500):
            u = r.normal(size=5)
            q = u + r.uniform(-1, 1, 5)
            j, t, b = verify(q, q + 1, u)
            self.assertLessEqual(t, 2)
            self.assertLessEqual(u.max() - u[j], b + 1e-12)

    def test_design(self):
        rng = np.random.default_rng(32)
        J = rng.normal(size=(5, 32, 4))
        H = 5 * np.eye(4)
        V = np.eye(4)[:, :2]
        for j, val in enumerate(utility(H, J, V)):
            self.assertAlmostEqual(
                val, np.log(np.linalg.det((H + J[j].T @ J[j])[:2, :2]) / 25)
            )

    def test_timing(self):
        y = np.array([[-1, 1, -1, -1, -1]])
        q = metrics(y, np.roll(y, 2), 0.5, True)
        self.assertEqual(q["f1_0.5"], 0)
        self.assertEqual(q["f1_1"], 1)
        self.assertAlmostEqual(metrics(y, y + 3, 0.5, True)["rel"], 0)

    def test_blinding(self):
        a = np.arange(12) * 0.05
        seen = []

        def read(j):
            seen.append(j)
            return np.array([j])

        k = pick(a, read, "adaptive", 11)
        self.assertEqual(set(seen), set(k[:-1]))

    def test_archive(self):
        for name in dims:
            y = np.load(C / f"{name}-train.npz")["y"]
            assert y.shape == (512, 3, 128) and np.isfinite(y).all()

    def test_observations(self):
        for d in dims.values():
            sets = [
                {tuple(anchor(i, d)[0]) for i in group}
                for group in (range(16), range(1000, 1024), range(2000, 2016))
            ]
            self.assertEqual(len(set.union(*sets[:2])), 40)
            self.assertFalse(sets[2] & (sets[1] | sets[0]))


if __name__ == "__main__":
    unittest.main()
