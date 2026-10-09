"""Can a learned correction improve the adaptive integrator at equal step cost?"""

import time
from functools import lru_cache
import numpy as np
import torch
from adapt_data import file, modes, configs
from cell_search import train
from cells import conductance
from common import LOG, MODELS, path, atomic, log, lock
from hybrid import guard
from precision import candidate
from refine import linear_predict, linear_solution

scales = {"tight8": 0.012, "mid8": 0.05, "loose4": 0.12, "rapid4": 0.25}


def adaptive_input(z, v="base"):
    def pack(q):
        return q.reshape(2, 9, 80, 5).transpose(0, 1, 3, 2)

    d = pack(z["cell"])
    u = pack(z["volt"].reshape(2, 12, 400)[:, 3:])
    # Adaptive spikes are quantized on the reference clock but always produced
    # by our own state evolution, never supplied by the target.
    h = conductance(z["gids"], z["times"], 40, z["p"], v)[:, :, :4]
    a = z["activity"].reshape(2, 12, 80, 5, 2)[:, 3:].sum(3).transpose(0, 1, 3, 2)
    return np.concatenate([d, u, h, a], 2).astype("f")


@lru_cache(maxsize=2)
def dataset(m, s, n):
    assert s in ("train", "val")
    ab = []
    x = []
    y = []
    for i in range(n):
        with np.load(file(s, i, m)) as z, np.load(path(s, i, 40)) as f:
            np.testing.assert_array_equal(z["p"], f["p"])
            ab.append((z["p"][:2] - 1) / 0.4)
            x.append(adaptive_input(z))
            y.append(f["cell"][:, :, ::5])
    return tuple(torch.from_numpy(np.array(v, "f")) for v in (x, ab, y))


def ready(m, c):
    return all(
        file(s, i, m).is_file()
        for s, num in [("train", c), ("val", 128)]
        for i in range(num - 1, -1, -1)
    )


def ridge(m, c):
    dest = MODELS / f"adaptive-ridge-{m}-{c}.npz"
    if dest.is_file():
        return

    def dense(data):
        x, g, y = data
        return x[:, :, :, :5].sum(2), g, y.sum(2)

    sol = linear_solution(dense(dataset(m, "train", c)))
    v, _, u = dense(dataset(m, "val", 128))
    d = u.sum(1).numpy()
    q = linear_predict(sol, v.numpy())
    rel = np.mean(np.linalg.norm(q.sum(1) - d, axis=1) / np.linalg.norm(d, axis=1))
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **sol, rel=rel, mode=m, count=c)
    dest.with_suffix(".tmp").replace(dest)
    print("ridge", m, c, round(rel, 7), flush=True)
    log("adaptive_ridge", method=m, count=c, rel=rel)


def main():
    stop = time.monotonic() + 4650
    queue = []
    for m in modes:
        queue.append((m, 512, 1200, 11, "full"))
    for m in modes:
        queue.append((m, 512, 1200, 11, "receptor"))
    queue.extend(
        [
            (m, 2048 if m != "tight8" else 1024, 3200, seed, "full")
            for seed in [11, 29, 67]
            for m in modes
        ]
    )
    queue.extend([("mid8", 4096, 6400, 11, "full"), ("loose4", 2048, 6400, 11, "full")])
    atomic(LOG / "adaptive_train_plan.json", queue)
    for j, (m, c, steps, seed, channels) in enumerate(queue):
        while not ready(m, c):
            time.sleep(12)
            guard(stop)
        guard(stop)
        atomic(
            LOG / "adaptive_train.json",
            dict(
                index=j, total=len(queue), method=m, count=c, step_goal=steps, seed=seed
            ),
        )
        ridge(m, c)
        n = 40 // configs()[m]["maximum"]
        cfg = candidate(
            n,
            c,
            steps,
            "adaptive-" + m + "-" + channels,
            seed,
            numerical=m,
            residual=scales[m],
            lr=0.002,
            mode=channels,
        )
        train(cfg, stop, lambda n, c: (dataset(m, "train", c), dataset(m, "val", 128)))
    atomic(LOG / "adaptive_train.json", dict(total=len(queue), completed=len(queue)))


if __name__ == "__main__":
    with lock("adtrain"):
        main()
