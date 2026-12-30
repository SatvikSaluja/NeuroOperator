from systems import *

if __name__ == "__main__":
    name = sys.argv[1]
    start = int(sys.argv[2])
    stride = int(sys.argv[3])
    d = dims[name]
    if name == "hnn":
        sys.path.insert(0, "phase14/fitting")
        del sys.argv[1:]  # Phase 6 reads argv[1] as a simulator config path.
        from physical import Cell

        c = Cell()
        c.sim.steps = 20
    for i in range(start, 64, stride):
        guard()
        f = C / f"policy-{name}-{i}.npz"
        if f.exists():
            continue
        a = np.random.default_rng(160000 + i).uniform(0.2, 0.8, d)
        h = 0.001 * np.eye(d)
        q = np.vstack([a, a + h, a - h])
        if name == "hnn":
            y = np.stack([c.solve(p, protocol()) for p in q])
        else:
            y = simulate(
                name, q.repeat(6, 0), np.tile(protocol(), (len(q), 1)), 0.5
            ).reshape(len(q), 6, -1)
        save(f, a=a, y=y[0], J=((y[1 : 1 + d] - y[1 + d :]) / 0.002).transpose(1, 2, 0))
