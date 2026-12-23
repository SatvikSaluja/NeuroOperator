from base import D, T, cfg, dt, guard, log, np, path, save, stimulus, time
from hnn_core.cells_default import basket, pyramidal
from hnn_core.network_builder import load_custom_mechanisms
from neuron import h

load_custom_mechanisms(False)
h.load_file("stdrun.hoc")
h.celsius = 37
h.dt = cfg["dt"]
steps = round(dt / h.dt)
assert abs(steps * h.dt - dt) < 1e-10


class Cell:
    def __init__(self, j, layer="L2"):
        self.c = (
            pyramidal(layer + "_pyramidal", gid=j)
            if j % 2 == 0
            else basket(layer + "_basket", gid=j)
        )
        self.c.build()
        self.s = self.c._nrn_sections["soma"](0.5)
        self.g = [self.s.hh2.gnabar, self.s.hh2.gkbar]
        self.cl = h.IClamp(self.s)
        self.cl.delay = 0
        self.cl.dur = 1e5
        self.syn = []
        self.nc = []
        for typ in ("ampa", "gabaa"):
            syn = h.Exp2Syn(self.s)
            for k, v in self.c.synapses[typ].items():
                setattr(syn, k, v)
            self.syn.append(syn)
            self.nc.append(h.NetCon(None, syn))


def solve(cells, x, p, coupled=False, *, edges=None):
    if edges is not None and not coupled:
        raise ValueError("edges require coupled=True")
    start = time.perf_counter()
    for c, a in zip(cells, p):
        c.s.hh2.gnabar = c.g[0] * a[2]
        c.s.hh2.gkbar = c.g[1] * a[3]
    h.finitialize(-65)
    y = np.empty((len(cells), T))
    events = x[:, 1:].copy()
    for t in range(T):
        for j, c in enumerate(cells):
            c.cl.amp = x[j, 0, t]
            for k in (0, 1):
                w = events[j, k, t] * p[j, k]
                if w:
                    c.nc[k].weight[0] = w
                    c.nc[k].event(h.t)
        for _ in range(steps):
            h.fadvance()
        for j, c in enumerate(cells):
            y[j, t] = c.s.v
            if coupled and y[j, t] >= 0 and (t == 0 or y[j, t - 1] < 0) and t + D < T:
                if edges is None:
                    events[(j + 1) % len(cells), j % 2, t + D] += cfg["coupling"][j % 2]
                else:
                    events[:, j % 2, t + D] += edges[j]
    assert np.isfinite(y).all() and y.min() > -150 and y.max() < 100
    return y, time.perf_counter() - start


def generate(s, i, cells):
    x, p, k = zip(*(stimulus(s, i, j) for j in range(len(cells))))
    x = np.stack(x)
    p = np.stack(p)
    y, cost = solve(cells, x, p)
    out = dict(x=x, p=p, y=y, kind=k, cost=cost)
    if s == "pair":
        out["linked"], out["linked_cost"] = solve(cells, x, p, True)
    if s == "sensitivity":
        out["jac"] = np.stack(
            [
                (solve(cells, x, p + e)[0] - solve(cells, x, p - e)[0]) / (2 * cfg["h"])
                for e in np.eye(4) * cfg["h"]
            ]
        )
    if s == "bank":
        grid = (
            np.array(np.meshgrid(*([np.linspace(0.85, 1.15, 5)] * 2))).reshape(2, -1).T
        )
        out["grid"] = grid
        out["bank"] = np.stack(
            [
                solve(cells, x, np.c_[np.tile(g, (len(cells), 1)), p[:, 2:]])[0]
                for g in grid
            ]
        )
    return out


def main():
    cells = [Cell(0), Cell(1)]
    for i in range(4):
        a = generate("train", i, cells)
        b = generate("train", i, cells)
        np.testing.assert_array_equal(a["y"], b["y"])
        print("pilot", i, a["cost"], a["y"].max(1), flush=True)
    for s, n in cfg["splits"].items():
        for i in range(n):
            guard()
            f = path(s, i)
            if f.exists():
                continue
            a = generate(s, i, cells)
            save(f, lambda w: np.savez_compressed(w, **a))
            if i % 64 == 0:
                log("simulation", split=s, index=i)
        print(s, n, flush=True)
        log("data_complete", split=s, n=n)


if __name__ == "__main__":
    main()
