"""Zero-shot transfer to finer numerical reference clocks. No retraining.

Both numerical and neural corrections use only a paid solve at their input
resolution. A parameter-free rescaling tests transfer of leading error order.
"""

import sys
import time
import numpy as np
from cases import BASE, persist, signature
from protocol import locked, catalogue
from runner import run_jobs
from reference_cohort import design, file
from stats5 import write, compare, waveform

BATCH = 4
CLOCKS = [40, 80, 160, 320]


def destination(job):
    i, n = job
    return BASE / "transfer" / f"{i:03}-{n}.npz"


def ready(job):
    d = destination(job)
    if not d.is_file():
        return False
    with np.load(d) as f:
        assert str(f["lock"]) == signature()
    return True


def forecast(job):
    from adaptive import integrate
    from predict5 import fitted, restore
    from cells import features
    import torch

    start, n = job
    p = np.array(design()["schedules"][start : start + BATCH])
    wall = {}
    out = {}
    for k, name in [(2, "F20"), (4, "F10")]:
        tic = time.perf_counter()
        ordinary = [
            integrate(a, maximum=k, fixed=True, baskets=False, lib="swift", ticks=n)
            for a in p
        ]
        out[f"Q{k}"] = np.array([a["y"] for a in ordinary])
        wall[f"Q{k}"] = time.perf_counter() - tic
        if k == 2:
            tic = time.perf_counter()
            u = []
            for a in ordinary:
                # Restore the coarse endpoint conventions of the v1 checkpoints.
                a["volt"] = a["volt"].astype("f")
                a["cell"] = a["cell"].astype("f")
                ix = a["gids"] < 24
                a["times"][ix] = (
                    np.ceil(a["times"][ix] * (n // 2) - 1e-6) / (n // 2) + 1.0e-10
                )
                u.append(features(a, n // 2, clock=n))
            x = torch.from_numpy(np.stack(u))
            g = torch.tensor((p[:, :2] - 1) / 0.4, dtype=torch.float32)
            wall["features"] = time.perf_counter() - tic
            for label in ["D20net", "D20shift"]:
                tic = time.perf_counter()
                with torch.no_grad():
                    pred = (
                        torch.stack(
                            [
                                restore(m)(x, g).sum(2)
                                for m in catalogue()[label]["models"]
                            ]
                        )
                        .double()
                        .mean(0)
                        .numpy()
                    )
                out[label] = pred
                out[label + "Scaled"] = out["Q2"] + (pred - out["Q2"]) * (40 / n) ** 2
                wall[label] = time.perf_counter() - tic
        for suffix, factor in [("", 1.0), ("Scaled", 40 / n)]:
            if n == 40 and suffix:
                out[name + suffix] = out[name]
                continue
            opt = dict(fitted()[name])
            opt["closure"] = np.array(opt["closure"]) * factor
            tic = time.perf_counter()
            out[name + suffix] = np.stack(
                [integrate(a, lib="swift", ticks=n, **opt)["y"] for a in p]
            )
            wall[name + suffix] = time.perf_counter() - tic
    if n == 320:
        out["projected"] = np.stack(
            [integrate(a, lib="swift", ticks=n, maximum=1)["y"] for a in p]
        )
    persist(
        destination(job),
        dict(
            **out,
            p=p,
            n=n,
            wall=np.array(list(wall.values())),
            timed=np.array(list(wall)),
        ),
    )


def report():
    truth = {}
    for n in [20, *CLOCKS]:
        data = []
        for j, p in enumerate(design()["schedules"]):
            with np.load(file(j, n)) as r:
                np.testing.assert_array_equal(p, r["p"])
                data.append(r["y"])
        truth[n] = np.array(data)
    summary = []
    paired = []
    for n in CLOCKS:
        files = []
        for i in range(0, 64, BATCH):
            job = (i, n)
            assert ready(job)
            with np.load(destination(job)) as z:
                np.testing.assert_array_equal(
                    z["p"], design()["schedules"][i : i + BATCH]
                )
                files.append(
                    {k: z[k] for k in z if k not in ["p", "n", "wall", "timed", "lock"]}
                )
        signals = {k: np.concatenate([a[k] for a in files]) for k in files[0]}
        for m, y in truth.items():
            if m < n:
                signals["HNN" + str(m)] = y
        errors = {}
        for name, z in signals.items():
            m = waveform(z, truth[n])
            errors[name] = m["rel"]
            summary.append(
                dict(
                    reference=n,
                    model=name,
                    **compare(m["rel"]),
                    median=np.median(m["rel"]),
                    rms_ratio=np.linalg.norm(z - truth[n]) / np.linalg.norm(truth[n]),
                    p95=np.quantile(m["rel"], 0.95),
                    upper=m["upper"].mean(),
                    deep=m["deep"].mean(),
                    latency=m["latency"].mean(),
                    power=m["power"].mean(),
                )
            )
        pairs = [
            ("Q2", "HNN" + str(n // 2)),
            ("D20net", "Q2"),
            ("D20netScaled", "Q2"),
            ("D20shift", "Q2"),
            ("D20shiftScaled", "Q2"),
            ("F20", "Q2"),
            ("F20Scaled", "Q2"),
            ("F10", "Q4"),
            ("F10Scaled", "Q4"),
        ]
        if n >= 80:
            pairs.extend(
                [("Q4", "HNN" + str(n // 4)), ("F10Scaled", "HNN" + str(n // 4))]
            )
        for a, b in pairs:
            paired.append(
                dict(
                    reference=n,
                    candidate=a,
                    control=b,
                    **compare(errors[a] - errors[b]),
                )
            )
        print(n, {k: round(v.mean(), 7) for k, v in errors.items()})
    write("clock_transfer.csv", summary)
    write("clock_paired.csv", paired)


if __name__ == "__main__":
    locked()
    if sys.argv[1] == "evaluate":
        report()
    else:
        tasks = [(i, n) for n in CLOCKS for i in range(0, 64, BATCH)]
        run_jobs(
            "clock_predictions", tasks, forecast, ready, maxworkers=int(sys.argv[1])
        )
