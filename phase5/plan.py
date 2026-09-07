"""Immutable case vectors plus compact, ordered rectangular job blocks."""

import hashlib
import json

import numpy as np
from common import CAP, ROOT
from scipy.stats import qmc


def generate():
    sizes = {
        "train": 8192,
        "random": 2048,
        "val": 256,
        "cal": 192,
        "final": 256,
        "timing": 96,
        "extrap": 96,
        "double": 96,
    }
    schedules = {}
    offset = 0
    for j, (split, n) in enumerate(sizes.items()):
        r = np.random.default_rng(531000 + j)
        z = (
            qmc.Sobol(4, scramble=True, seed=51739).random_base2(13)
            if split == "train"
            else r.random((n, 4))
        )
        p = z * [0.8, 0.8, 8, 10] + [0.6, 0.6, 22, 47]
        if split == "timing":
            p[:, 2:] = z[:, 2:] * [4, 4] + [16, 59]
        if split == "extrap":
            k = np.arange(n) % 2
            p[np.arange(n), k] = (
                np.where(np.arange(n) % 4 < 2, 0.44, 1.44) + 0.12 * z[np.arange(n), k]
            )
        seeds = 1100000000 + 4096 * (offset + np.arange(n))
        schedules[split] = np.c_[p, seeds, np.full(n, int(split == "double"))].tolist()
        offset += n
    blocks = []

    def add(s, l, h, ns, variants=("base",)):
        blocks.append([s, l, h, ns, list(variants)])

    add("val", 0, 128, [40, 20])
    add("train", 0, 512, [40, 20])
    add("val", 128, 256, [40, 20])
    add("train", 512, 2048, [40, 20])
    add("val", 0, 256, [25, 30, 32, 16])
    add("train", 0, 1024, [25, 30, 32, 16])
    add("random", 0, 2048, [40, 20])
    add("train", 2048, 4096, [40, 20])
    for s, n in [("train", 128), ("val", 32)]:
        add(s, 0, n, [40, 20, 30], ["a+", "a-", "b+", "b-", "swap", "nmda", "gabab"])
    add("train", 1024, 2048, [25, 30])
    add("train", 4096, 8192, [40, 20])
    for s in ("cal", "final", "timing", "extrap", "double"):
        add(s, 0, sizes[s], [40, 20, 25, 30, 32, 16])
    add(
        "final",
        0,
        64,
        [40, 20, 25, 30, 32, 16],
        ["a+", "a-", "b+", "b-", "swap", "nmda", "gabab"],
    )
    manifest = {
        "version": 1,
        "parent": "a3ca5c8",
        "seed": 51739,
        "units": "integration steps per ms",
        "schedules": schedules,
        "blocks": blocks,
    }
    jobs = list(expand(manifest))
    assert len(set(jobs)) == len(jobs) <= CAP["max_simulations"]
    manifest["count"] = len(jobs)
    return manifest


def expand(plan):
    for s, l, h, ns, vs in plan["blocks"]:
        for i in range(l, h):
            for v in vs:
                for n in ns:
                    yield s, i, n, v


def parameters(plan, job):
    s, i, _n, v = job
    p = np.array(plan["schedules"][s][i])
    if v in ("a+", "a-", "b+", "b-"):
        p[int(v[0] == "b")] += 0.04 if v[1] == "+" else -0.04
    return p


def load():
    data = (ROOT / "SIMULATION_QUEUE.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == (ROOT / "queue.sha").read_text().strip()
    return json.loads(data)


if __name__ == "__main__":
    plan = generate()
    q = ROOT / "SIMULATION_QUEUE.json"
    data = json.dumps(plan, separators=(",", ":")).encode()
    if q.exists():
        assert data == q.read_bytes()
    else:
        q.write_bytes(data)
    (ROOT / "queue.sha").write_text(hashlib.sha256(data).hexdigest() + "\n")
    print(plan["count"], len(plan["blocks"]))
