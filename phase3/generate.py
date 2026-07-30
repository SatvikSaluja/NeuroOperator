import csv
import json
import multiprocessing as mp
import resource
import sys
import time
from unittest.mock import patch

import hnn_core as h
import numpy as np
from circuit import network
from design import base, settings, traces
from events import events
from hnn_core.cell import _get_gaussian_connection


def graph():
    net = network(1, 1, 26, 52, 42)
    nodes = []
    for pop in net.cell_types:
        for g, pos in zip(net.gid_ranges[pop], net.pos_dict[pop]):
            nodes.append({"gid": g, "pop": pop, "x": pos[0], "y": pos[1], "z": pos[2]})
    edges = []
    for c in net.connectivity:
        src, dst = c["src_type"], c["target_type"]
        loc = c["loc"]
        cell = net.cell_types[dst]["cell_object"]
        sects = cell.sect_loc.get(loc, [loc])
        for u, targets in c["gid_pairs"].items():
            pos = net.pos_dict[src][u - net.gid_ranges[src][0]]
            for v in targets:
                dest = net.pos_dict[dst][v - net.gid_ranges[dst][0]]
                w, d = _get_gaussian_connection(
                    pos, dest, c["nc_dict"], net._inplane_distance
                )
                for sect in sects:
                    edges.append(
                        {
                            "source": u,
                            "target": v,
                            "src": src,
                            "dst": dst,
                            "section": sect,
                            "location": loc,
                            "receptor": c["receptor"],
                            "is_drive": int(src in net.external_drives),
                            "distance": np.linalg.norm(np.subtract(pos[:2], dest[:2])),
                            "realized_weight": w * c["nc_dict"]["gain"],
                            "realized_delay": d,
                        }
                    )
    assert len(nodes) == 24 and not any(
        e["src"].startswith("L5") and e["dst"].startswith("L2") for e in edges
    )
    for name, rows in [("nodes", nodes), ("edges", edges)]:
        with (base / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(len(nodes), len(edges), sum(e["is_drive"] for e in edges))


def jobs(stage):
    if stage == "bank":
        for i, p in enumerate(settings("new")[:24]):
            for j, (a, b) in enumerate(np.ndindex((4, 4))):
                yield ["bank", 16 * i + j, [0.7 + 0.2 * a, 0.7 + 0.2 * b, *p[2:]], 0.05]
        return
    if stage == "contrast":
        for tag, i, p, _ in jobs("main"):
            if tag == "swap" or tag.startswith("new0"):
                yield ["low" + tag, i, p, 0.05]
        return
    for k in ["fit", "new", "val"]:
        for i, p in enumerate(settings(k)):

            def case(tag, dt=0.025, a=0, b=0, p=p, i=i):
                q = p.copy()
                q[:2] += [a, b]
                return [tag, i, q.tolist(), dt]

            if stage == "pilot" and k == "fit" and i < 8:
                for label, dt in [("fine", 0.025), ("dt05", 0.05), ("dt10", 0.1)]:
                    yield case(label, dt)
            if stage == "main":
                if k == "new":
                    yield case("new")
                    yield case("swap")
                if (k == "fit" and i < 48) or (k == "new" and i < 24):
                    for j, step in enumerate([0.04, 0.01] if k == "new" else [0.04]):
                        for l, (a, b) in enumerate(
                            [(step, 0), (-step, 0), (0, step), (0, -step)]
                        ):
                            yield case(k + str(j) + str(l), 0.025, a, b)
                    if k == "new" and i < 16:
                        for l, (a, b) in enumerate(
                            [(1, 1), (1, -1), (-1, 1), (-1, -1)]
                        ):
                            yield case("cross" + str(l), 0.025, 0.04 * a, 0.04 * b)
            if stage == "coarse" and i < 256:
                yield case("low" + k, float((base / "dt").read_text()))


def run(job):
    tag, i, p, dt = job
    file = base / f"data/{tag}_{i}.npz"
    if file.exists():
        with np.load(file) as f:
            assert np.allclose(f["p"], p, rtol=0, atol=1e-9) and f["dt"] == dt
        return
    start = time.perf_counter()
    n = network(*p)
    e = events(p)
    if tag in ("swap", "lowswap"):
        rng = np.random.default_rng(578 + i)
        for l, r in [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]:
            e[l:r] = rng.permutation(e[l:r])
    init = type(n)._instantiate_drives

    def assign(obj, tstop, n_trials):
        init(obj, tstop, n_trials)
        for name, l, r in [("prox0", 0, 24), ("dist", 24, 45)]:
            a = obj.external_drives[name]["events"][0]
            if tag in ("swap", "lowswap"):
                a[:] = [[float(t)] for t in e[l:r]]
            np.testing.assert_array_equal(np.array(a).ravel(), e[l:r])

    with patch.object(type(n), "_instantiate_drives", assign):
        dip = h.simulate_dipole(n, tstop=80.0, dt=dt, n_trials=1, verbose=False)[0]
    y = np.stack([dip.data[k] for k in ["L2", "L5"]])
    assert np.isfinite(y).all() and np.allclose(y.sum(0), dip.data["agg"], atol=1.0e-12)
    # Store on common quarter-ms grid, interpolate only coarse intermediate points.
    y = np.stack([np.interp(np.arange(321) * 0.25, dip.times, row) for row in y])
    tmp = file.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        y=y,
        p=p,
        e=e,
        dt=dt,
        seconds=time.perf_counter() - start,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    tmp.replace(file)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "pilot":
        graph()
    path = base / (stage + ".json")
    items = (
        json.loads(path.read_text())
        if stage in ("replay", "confirm")
        else list(jobs(stage))
    )
    path.write_text(json.dumps(items))
    t = time.perf_counter()
    if stage == "pilot":
        for job in items:
            run(job)
        for k in ["fine", "dt05", "dt10"]:
            err = traces(k, 8) - traces("fit", 8)
            print(
                k,
                np.max(abs(err)),
                np.mean(
                    np.linalg.norm(err.sum(1), axis=1)
                    / np.linalg.norm(traces("fit", 8).sum(1), axis=1)
                ),
                np.median(
                    [np.load(base / f"data/{k}_{i}.npz")["seconds"] for i in range(8)]
                ),
                flush=True,
            )
    else:
        with mp.get_context("spawn").Pool(
            2 if stage == "coarse" else 5, maxtasksperchild=160
        ) as pool:
            for i, _ in enumerate(pool.imap(run, items)):
                if i % 64 == 0 or i == len(items) - 1:
                    print(
                        json.dumps({"n": i + 1, "wall": time.perf_counter() - t}),
                        flush=True,
                    )
