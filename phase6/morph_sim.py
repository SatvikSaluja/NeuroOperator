"""Vary dendritic geometry at fixed section topology and segment count."""

import sys
import time

from base import T, cfg, guard, log, np, path, save, stimulus
from sim import Cell, solve


def sample(c, initial, s, i):
    rng = np.random.default_rng([cfg["seed"], 43, list(cfg["splits"]).index(s), i])
    a = rng.uniform(0.85, 1.15, 6)
    if s == "shift":
        a[i % 3] = [0.7, 1.3][(i // 3) % 2]
    for key, sec in c.c._nrn_sections.items():
        length, diam, cm, nseg = initial[key]
        if key != "soma":
            sec.L = length * a[1 if "basal" in key else 0]
            sec.diam = diam * a[2]
            assert abs(sec.L - length * a[1 if "basal" in key else 0]) < 1e-3
        sec.cm = cm * a[3]
        assert nseg == sec.nseg
    p = np.array([[1.0, 1.0, *a[4:]]])

    def pulse(amp):
        x = np.zeros((1, 3, T))
        x[0, 0, 8:116] = amp
        return solve([c], x, p)[0][0]

    start = time.perf_counter()
    sub = pulse(-0.05)
    weak = pulse(0.06)
    strong = pulse(0.95)
    lo = 0.0
    hi = 1.0
    for _ in range(9):
        mid = (lo + hi) / 2
        if pulse(mid).max() >= 0:
            hi = mid
        else:
            lo = mid
    spikes = np.nonzero((strong >= 0) & (np.r_[-65, strong[:-1]] < 0))[0]
    probe = np.array(
        [sub[15], sub[100], weak[100], hi, len(spikes), spikes[0] if len(spikes) else T]
    )
    cost = time.perf_counter() - start
    # Interleave all input families. Offset seed streams across splits and identities.
    records = []
    for j in range(cfg["per_cell"]):
        x, _, kind = stimulus(s, i * cfg["per_cell"] + j, 0)
        y, t = solve([c], x[None], p)
        records.append((x, y[0], kind, t))
    x, y, k, t = map(np.array, zip(*records))
    return dict(scale=a, probe=probe, probe_cost=cost, x=x, y=y, kind=k, cost=t)


def main():
    s = sys.argv[2]
    c = Cell(0)
    initial = {
        k: (v.L, v(0.5).diam, v.cm, v.nseg) for k, v in c.c._nrn_sections.items()
    }
    if s == "train":
        a = sample(c, initial, s, 0)
        sample(c, initial, s, 1)
        b = sample(c, initial, s, 0)
        print(
            "repeat",
            abs(a["y"] - b["y"]).max(),
            a["probe_cost"],
            a["cost"].mean(),
            flush=True,
        )
        np.testing.assert_allclose(a["y"], b["y"], atol=0.001, rtol=0)
    for i in range(cfg["splits"][s]):
        guard()
        f = path(s, i)
        if f.exists():
            continue
        a = sample(c, initial, s, i)
        assert all(np.isfinite(z).all() for z in a.values())
        save(f, lambda w: np.savez_compressed(w, **a))
    log("generated", split=s, n=cfg["splits"][s])
    print("done", s, flush=True)


if __name__ == "__main__":
    main()
