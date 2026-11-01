"""Do voltage and gate coefficients still help after timing is addressed?"""

import json, time
import numpy as np
from common import LOG, lock, log, path, atomic
from hybrid import guard, rule
from engine import run
from scipy.stats import qmc


def main():
    start = time.monotonic()
    opts = [[0.75, 0.0], [0.745, 0.0], [0.755, 0.0], [0.75, 0.01], [0.75, -0.01]]
    opts.extend(
        (
            qmc.Sobol(2, seed=4279).random_base2(5) * [0.04, 0.07] + [0.73, -0.035]
        ).tolist()
    )
    target = LOG / "recenter.json"
    result = (
        json.loads(target.read_text())
        if target.exists()
        else {"coefficients": opts, "errors": {}}
    )
    assert result["coefficients"] == opts
    ids = list(range(len(opts)))
    for s, n, keep in [
        ("train", 6, 10),
        ("train", 24, 4),
        ("train", 64, 1),
        ("val", 128, 1),
    ]:
        for j in ids:
            key = f"{s}_{j}"
            r = result["errors"].setdefault(key, [])
            for k in range(len(r), n):
                if k % 8 == 0:
                    guard(start + 650)
                i = k + (5500 if s == "train" else 0)
                with np.load(path(s, i, 40)) as z:
                    p = z["p"]
                    y = z["y"].sum(0)
                cfg = rule(20, "deliver3")
                cfg.update(correct=[*opts[j], 0.0], kind="packed")
                q = run(p, **cfg)["y"].sum(0)
                r.append(np.linalg.norm(q - y) / np.linalg.norm(y))
            atomic(target, result)
        ids = sorted(ids, key=lambda j: np.mean(result["errors"][f"{s}_{j}"][:n]))[
            :keep
        ]
        print(
            s,
            n,
            ids[0],
            opts[ids[0]],
            round(np.mean(result["errors"][f"{s}_{ids[0]}"][:n]), 7),
            flush=True,
        )
    log(
        "theta_postcheck",
        trajectories=sum(len(x) for x in result["errors"].values()),
        seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    with lock("aux"):
        main()
