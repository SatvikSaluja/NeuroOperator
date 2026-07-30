import csv
import json
import unittest

import numpy as np
import torch
from design import base, settings, traces
from eval2 import configs, predict, seeds
from events import events
from fit import load, perturb
from graph import ADJ, GraphNet, make_inputs


class Tests(unittest.TestCase):
    def test_preintegration(self):
        with (base / "edges.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = {(r["source"], r["target"], r["section"], r["receptor"]) for r in rows}
        self.assertEqual(len(rows), 1521)
        self.assertEqual(len(keys), 1521)
        self.assertFalse(ADJ[:, :, :12, 12:].any())
        for i, p in enumerate(settings("new")):
            np.testing.assert_array_equal(
                events(p), np.load(base / f"data/new_{i}.npz")["e"]
            )

    def test_relabel(self):
        net, _ = load("graph", 11)
        p = settings("new")[:3]
        x = make_inputs(p)
        g = torch.tensor(p[:, :2]).float()
        before = net(x, g)
        perm = torch.randperm(24)
        net.fixed = net.fixed[perm]
        net.group = net.group[:, perm]
        net.adj = net.adj[:, :, perm][:, :, :, perm]
        torch.testing.assert_close(before, net(x[:, perm], g), atol=2e-5, rtol=1e-5)

    def test_routing(self):
        m = GraphNet("graph")
        s = torch.zeros(2, 24, 80)
        s[:, 0, 10] = 1
        z = m.transport(s, torch.tensor([0.7, 1.3]))
        self.assertTrue(z[0, 15:, 2].abs().max() > 0)
        torch.testing.assert_close(z[0], z[1])
        s.zero_()
        s[:, 12, 10] = 1
        z = m.transport(s, torch.tensor([0.7, 1.3]))
        torch.testing.assert_close(z[0, 15:, 2] * 1.3, z[1, 15:, 2] * 0.7)
        self.assertTrue(z[0, 15:, 2].abs().max() > 0)
        self.assertFalse(z[:, :, :, :11].any())

    def test_causal(self):
        p = settings("new")[:3]
        x = make_inputs(p)
        g = torch.tensor(p[:, :2]).float()
        net, _ = load("graph", 11)
        orig = net(x, g)
        x[:, :, :, 40:] += 1
        torch.testing.assert_close(
            orig[:, :, :40], net(x, g)[:, :, :40], atol=1e-6, rtol=0
        )
        g[:, 1] += 0.2
        torch.testing.assert_close(
            orig[:, 0, :40], net(x, g)[:, 0, :40], atol=1.0e-6, rtol=0
        )
        y = perturb("new", 0, 24)
        np.testing.assert_allclose(y[:, 2, 0], y[:, 3, 0], atol=1.0e-12)

    def test_assignment(self):
        p = settings("new")[:4]
        e = np.stack([np.load(base / f"data/swap_{i}.npz")["e"] for i in range(len(p))])
        g = torch.tensor(p[:, :2]).float()
        m, _ = load("pool", 11)
        torch.testing.assert_close(
            m(make_inputs(p, pooled=True), g),
            m(make_inputs(p, e, True), g),
            atol=3.0e-5,
            rtol=1.0e-5,
        )
        for name in ["H", "B"]:
            q = predict(configs[name], p, seeds)
            np.testing.assert_allclose(
                q, predict(configs[name], p, seeds, e), atol=2.0e-8
            )

    def test_records(self):
        seen = set()
        for part in [
            "pilot",
            "main",
            "coarse",
            "replay",
            "contrast",
            "bank",
            "confirm",
        ]:
            for k, i, p, dt in json.loads((base / f"{part}.json").read_text()):
                path = base / f"data/{k}_{i}.npz"
                self.assertNotIn(path, seen)
                seen.add(path)
                with np.load(path) as f:
                    self.assertEqual(f["dt"], dt)
                    np.testing.assert_allclose(f["p"], p, atol=1.0e-9, rtol=0)
                    self.assertEqual(f["y"].shape, (2, 321))
                    self.assertTrue(np.isfinite(f["y"]).all())
        self.assertEqual(len(seen), 1872)
        self.assertFalse(set(settings("new")[:, 4]) & set(settings("fit")[:, 4]))
        np.testing.assert_allclose(traces("fine", 8), traces("fit", 8), atol=1.0e-11)


if __name__ == "__main__":
    unittest.main()
