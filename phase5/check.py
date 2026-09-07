"""Exercise each search branch and compare an interrupted fit with uninterrupted updates."""

import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from common import path
from learn import Patch, load_data, loss_fn
from plan import expand, load, parameters
from search import Q, config, fit


def main():
    p = load()
    keys = set(expand(p))
    assert len(keys) == p["count"]
    seeds = [int(r[4]) for split in p["schedules"].values() for r in split]
    assert np.min(np.diff(sorted(seeds))) >= 4096
    for s in ("train", "val"):
        for j in [0, 1, 12, 32]:
            for n in [20, 40]:
                f = path(s, j, n)
                with np.load(f) as d:
                    np.testing.assert_array_equal(
                        d["p"], parameters(p, (s, j, n, "base"))
                    )
                    np.testing.assert_allclose(
                        d["cell"].sum(1)[:, ::5], d["y"], atol=5e-9
                    )
                    assert np.isfinite(d["volt"]).all()
    data = {
        r: load_data("train", 4, 20, r) for r in ("grid", "dense", "moment", "cell")
    }
    for cfg in Q["screen"]:
        x, g, y = data[cfg["rep"]]
        m = Patch(cfg, x.shape[2])
        m.normalize(x, y)
        q = m(x, g)
        assert q.shape == y.shape
        loss_fn(m, q, y, cfg["loss"]).backward()
        m.eval()
        x2 = x.clone()
        x2[:, 1] *= 3
        g2 = g.clone()
        g2[:, 1] -= 1
        torch.testing.assert_close(m(x, g)[:, 0], m(x2, g2)[:, 0], rtol=0, atol=0)
    print("all 24 candidates and masks passed", flush=True)
    with tempfile.TemporaryDirectory() as t:
        a, b = Path(t) / "one.pt", Path(t) / "two.pt"
        c = config(1, seed=91, count=64, steps=80)
        c["cfg"]["drop"] = 0.05
        end = time.monotonic() + 180
        fit(c, 80, a, end)
        fit(c, 40, b, end)
        fit(c, 80, b, end)
        x, y = [torch.load(z, weights_only=True) for z in (a, b)]
        assert x["history"] == y["history"]
        for k, v in x["current"].items():
            assert torch.equal(v, y["current"][k])
        print(
            "resume exact, including sampler and dropout, last validation",
            x["history"][-1]["rel"],
        )


if __name__ == "__main__":
    main()
