import sim
from wiring_data import graph
from base import cfg, guard, np, path, save, sys

group = sys.argv[2]
cells = [
    sim.Cell(j, "L5" if group == "deep" and j % 2 == 0 else "L2") for j in range(16)
]
for i in range(cfg["splits"]["pair"]):
    guard()
    f = path(group + "16", i)
    if f.exists():
        continue
    x, p, _ = map(
        np.stack,
        zip(
            *(
                sim.stimulus("pair", 4096 + 128 * i + (i + j) % 4 + 4 * (j // 4), j)
                for j in range(16)
            )
        ),
    )
    g = graph(i)
    m = g["sparse"]
    opts = {k: (g[k], p) for k in ("ring", "rewired", "sparse")}
    for k, a in [("noEI", 0), ("noIE", 1)]:
        z = m.copy()
        z[a::2, 1 - a :: 2] = 0
        opts[k] = (z, p)
    opts["isolated"] = (0 * m, p)
    if group == "shallow":
        for r in range(10, 31, 5):
            opts[str(r)] = (m, 1 + np.sign(p - 1) * r / 100)
    if group == "duration":
        x = np.concatenate(
            [x]
            + [
                np.stack(
                    [
                        sim.stimulus(
                            "pair",
                            4096 + 128 * i + 16 * b + (i + j) % 4 + 4 * (j // 4),
                            j,
                        )[0]
                        for j in range(16)
                    ]
                )
                for b in range(1, 4)
            ],
            -1,
        )
        sim.T = 512
        opts = {"weak": (m, p), "strong": (4 * m, p)}
    d = dict(x=x, p=p)
    for k, (mat, q) in opts.items():
        y = sim.solve(cells, x, q, True, edges=mat)[0]
        assert np.isfinite(y).all()
        d.update({k: y, k + "_m": mat, k + "_p": q})
    save(f, lambda w: np.savez_compressed(w, **d))
    print(group, i, flush=True)
