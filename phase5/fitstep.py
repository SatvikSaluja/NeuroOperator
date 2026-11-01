"""Calibrate voltage damping and the voltage used in exponential gate updates.

Every score used for fitting here is on a Sobol training schedule. The
discovery cohort is evaluated only after choosing the coefficients.
"""

import time, json
import numpy as np
from scipy.stats import qmc
from common import LOG, ROOT, atomic, log, lock, path
from adaptive import integrate
from hybrid import guard

FIRST = [0.0156217922642827, -0.02706648634746671]


def fit(k, stop):
    tag = f"fitted{k}"
    dest = LOG / (tag + ".json")
    state = json.loads(dest.read_text()) if dest.exists() else {}
    p = []
    targets = []
    for i in range(5500, 5628):
        with np.load(path("train", i, 40)) as z:
            p.append(z["p"])
            targets.append(z["y"])

    def sweep(label, candidates, stages):
        assert np.isfinite(candidates).all()
        default = {"choices": candidates, "scores": [[] for _ in candidates]}
        group = state.setdefault(label, default)
        assert group["choices"] == candidates
        results = group["scores"]
        ids = list(range(len(candidates)))
        for count, limit in stages:
            for j in ids:
                guard(stop)
                coeff = candidates[j]
                for i in range(len(results[j]), count):
                    z = integrate(
                        p[i], lib="swift", maximum=k, fixed=True, closure=coeff
                    )
                    a = z["y"]
                    b = targets[i]
                    e = lambda x, y: np.linalg.norm(x - y) / np.linalg.norm(y)
                    scores = [e(a.sum(0), b.sum(0)), e(a[0], b[0]), e(a[1], b[1])]
                    if not np.isfinite(scores).all():
                        raise FloatingPointError(coeff)
                    results[j].append(scores)
                    if i % 16 == 15:
                        atomic(dest, state)
                atomic(dest, state)
            score = {j: np.mean(results[j][:count], 0) for j in ids}
            # Do not let L5 dominate every fitting choice. Keep the two
            # strongest upper-layer candidates as well as the joint leaders.
            order = lambda j: score[j] @ np.array([0.65, 0.2, 0.15])
            ids = sorted(ids, key=order)
            if limit > 1:
                top = sorted(ids, key=lambda j: score[j][1])[:2]
                ids = list(dict.fromkeys(ids[:limit] + top))
            print(k, label, count, ids[0], np.round(score[ids[0]], 6), flush=True)
        return candidates[ids[0]], candidates[min(ids, key=lambda j: score[j][1])]

    a = qmc.Sobol(2, seed=4031, scramble=True).random_base2(5)
    # Include analytic, training-pilot and diagnostic coefficients.
    pairs = [[0, 0], FIRST, [0.015, -0.025], [0.01, -0.02]] + (
        a * [0.054, 0.06] + [-0.018, -0.05]
    ).tolist()
    joint, upper = sweep("joint", [u * 2 for u in pairs], [(8, 10), (32, 4), (96, 1)])
    base = upper[:2] + joint[2:]
    u = qmc.Sobol(4, seed=1205, scramble=True).random_base2(5)
    refined = [base, joint, upper, FIRST * 2, [0.0, 0.0, 0.0, 0.0]] + (
        base + (u - 0.5) * [0.014, 0.014, 0.014, 0.014]
    ).tolist()
    best, _ = sweep("split", refined, [(8, 10), (32, 4), (128, 1)])
    count = sum(len(x) for g in state.values() for x in g["scores"])
    atomic(LOG / f"{tag}_choice.json", dict(maximum=k, fixed=True, closure=best))
    log("learn_closure", setting=k, choice=best, trajectory_count=count)
    print("choice", k, best, count, flush=True)
    return best


def main():
    stop = time.monotonic() + 1700
    a = fit(2, stop)
    b = fit(4, stop)
    settings = {
        "F20": dict(fixed=True, maximum=2, closure=a),
        "F10": dict(fixed=True, maximum=4, closure=b),
        "Fvar": dict(fixed=False, maximum=8, closure=a),
    }
    atomic(LOG / "layer_coefficients.json", settings)
    from adapt_data import file
    from plan import load

    plan = load()
    # Uniform training budgets. Preserve auxiliary trajectories if interrupted.
    jobs = [
        (s, l, r, m)
        for s, l, r in [
            ("val", 0, 128),
            ("train", 0, 512),
            ("train", 512, 2048),
            ("val", 128, 256),
        ]
        for m in settings
    ]
    atomic(LOG / "calibrated_jobs.json", jobs)
    for s, l, r, m in jobs:
        for i in range(l, r):
            if i % 32 == 0:
                guard(stop)
                atomic(LOG / "calibrated.json", dict(method=m, split=s, index=i))
            p = file(s, i, m)
            if p.exists():
                continue
            now = time.monotonic()
            z = integrate(np.array(plan["schedules"][s][i]), **settings[m], lib="swift")
            z["seconds"] = time.monotonic() - now
            for key in ["cell", "volt", "dense"]:
                z[key] = z[key].astype("f")
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **z, config=json.dumps(settings[m]))
            tmp.replace(p)
        print(m, s, l, r, flush=True)
        log("fitted_data", mode=m, split=s, begin=l, end=r)
    atomic(LOG / "calibrated.json", dict(complete=True, count=6912))


if __name__ == "__main__":
    with lock("aux"):
        main()
