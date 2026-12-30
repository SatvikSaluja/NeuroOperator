import os, sys, time
from pathlib import Path

sys.path.insert(0, "phase14/fitting")
from physical import Cell, steps, guard, np

c = Cell()
X = steps([0.55, 1.1, 0.275, 0.825, 1.375])
out = Path("phase15/cache/jac")
out.mkdir(exist_ok=True, parents=True)
slot = int(os.getenv("PART", "0"))
jobs = []
for d in [20, 10, 30]:
    for i in range(48):
        if i % 8 != slot:
            continue
        z = np.load(f"phase15/cache/input/{d}-{i}.npz")
        jobs.append((d, i, dict(z)))
queue = []
for loc in ["truth", "default", "hybrid", "cma", "abc"]:
    for dt in [0.025, 0.0125]:
        for h in [0.001, 0.0001]:
            for d, i, z in jobs:
                if loc not in z or (loc == "default" and i >= 2):
                    continue
                target = out / f"{d}-{i}-{loc}-{dt}-{h}.npz"
                queue.append((target, d, i, z, loc, dt, h))
if os.getenv("TAIL"):
    queue = [
        r
        for r in queue
        if r[4] == "cma"
        and (
            (r[1] in (10, 20) and r[5:] == (0.0125, 0.001))
            or (r[1] == 30 and r[5:] == (0.025, 0.0001))
        )
    ]
    queue = sorted(queue, key=lambda r: {20: 0, 10: 1, 30: 2}[r[1]])[
        int(os.getenv("TAIL")) - 1 :: 2
    ]
if os.getenv("CHECK_HOST"):
    queue = [
        r
        for r in queue
        if r[1] == 20 and r[2] == slot and r[4:] == ("truth", 0.025, 0.001)
    ]
    assert len(queue) == 1
elif os.getenv("MIDDLE"):
    queue = [r for r in queue if r[4] == "hybrid"][-24:][::-1] + [
        r for r in queue if r[4] == "cma"
    ][:24]
    assert len(queue) == 48
reverse = os.getenv("REVERSE") == "1"
if reverse:
    queue.reverse()
for idx, (target, d, i, z, loc, dt, h) in enumerate(queue):
    # Leave the primary worker its in-flight solve plus three more.
    if reverse and sum(not task[0].exists() for task in queue[idx:]) <= 4:
        break
    if target.exists() and not os.getenv("CHECK_HOST"):
        continue
    guard()
    start = time.monotonic()
    c.sim.h.dt = dt
    c.sim.steps = round(0.5 / dt)
    a = z[loc]
    y = c.solve(a, X)
    if loc == "truth" and i < 32 and dt == 0.025:
        np.testing.assert_allclose(y[:2], z["y"], rtol=0, atol=1e-5)

    def run(q):
        guard()
        return c.solve(q, X)

    J = np.stack([(run(a + e) - run(a - e)) / (2 * h) for e in np.eye(d) * h / 0.3])
    ranges = np.array([])
    if loc == "default" and dt == 0.025 and h == 0.001:
        ranges = np.stack([run(a + e) - run(a - e) for e in np.eye(d) * 0.5])
    assert np.isfinite(J).all()
    scale = np.array([r[0][2] for r in c.params[:d]])
    if os.getenv("CHECK_HOST"):
        with np.load(target) as old:
            for key, v, threshold in [("J", J, 1e-6), ("y", y, 1e-5)]:
                np.testing.assert_allclose(v, old[key], atol=threshold, rtol=0)
                print(slot, key, float(np.max(abs(v - old[key]))), flush=True)
        continue
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, J=J, y=y, a=a, scale=scale, ranges=ranges)
    try:
        os.link(tmp, target)
    except FileExistsError:
        with np.load(target) as old:
            np.testing.assert_allclose(old["J"], J, atol=1e-8, rtol=1e-8)
    finally:
        tmp.unlink()
    print(target, round(time.monotonic() - start, 2), flush=True)
    if os.getenv("PILOT"):
        sys.exit()
