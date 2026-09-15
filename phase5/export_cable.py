"""Export single-rank HNN anatomy after initialization, before advancing simulated time."""

import csv
import sys
from pathlib import Path

import hnn_core.network_builder as nb
import numpy as np
from circuit import network
from hnn_core.network_builder import NetworkBuilder
from neuron import h
from spatial import remesh

base = Path("phase5/cable")


def assemble(kind="full"):
    net = network(1, 1, 26, 52, 42)
    if kind != "full":
        remesh(net, kind)
    net._instantiate_drives(tstop=80.0, n_trials=1)
    net._tstop = 80.0
    net._dt = 0.025
    net._verbose = False
    for flag in ["vsec", "isec", "ca"]:
        net._params["record_" + flag] = False
    builder = NetworkBuilder(net, trial_idx=0)
    h.dt = 0.025
    h.celsius = net._params["celsius"]
    nb._PC.set_maxstep(10)
    h.finitialize()
    h.fcurrent()
    assert h.t == 0 and h.celsius == 37.0 and h.secondorder == 0
    assert h.nrnunit_use_legacy() == 1 and all(
        c.dipole[0] == 0 for c in builder._cells if hasattr(c, "dipole")
    )
    raw = {}
    targets = {}
    soma = {}
    for c in builder._cells:
        for j, (name, sec) in enumerate(c._nrn_sections.items()):
            assert sec.orientation() == 0 and sec.nseg % 2
            targets[c.gid, name] = sec(0.5).node_index()
            if name == "soma":
                soma[c.gid] = sec(0.5).node_index()
            prior = -1
            for sg in sec.allseg():
                index = sg.node_index()
                if sg.x == 0 and sec.parentseg() is not None:
                    prior = index
                    continue
                assert index not in raw and index > prior
                area = sg.area()
                coef = 1.0 / sg.ri() if prior >= 0 else 0.0
                # raw fA m axial current projection for each link
                z = 0.0
                if hasattr(c, "dipole") and sg.x > 0:
                    z = sg.dipole.ztan if area else c.dipole_pp[j].ztan
                    if not area:
                        assert c.dipole_pp[j].get_segment().sec == sec
                row = [c.gid, prior, coef, z, sg.v, area]
                if area:
                    assert sg.ena == 50 and sg.ek == -77
                    row.extend(
                        [
                            sg.cm,
                            sg.gnabar_hh2,
                            sg.gkbar_hh2,
                            sg.gl_hh2,
                            sg.el_hh2,
                            sg.m_hh2,
                            sg.h_hh2,
                            sg.n_hh2,
                        ]
                    )
                    for key in [
                        "gbar_km",
                        "n_km",
                        "gbar_ca",
                        "m_ca",
                        "h_ca",
                        "gbar_ar",
                        "m_ar",
                        "gbar_cat",
                        "m_cat",
                        "h_cat",
                        "gbar_kca",
                        "n_kca",
                        "taur_cad",
                        "cai",
                        "eca",
                    ]:
                        row.append(getattr(sg, key, 0.0))
                raw[index] = row
                prior = index
    # Group nodes by cell type, internal nodes first within each group. Elimination
    # uses a separate topological order to keep channel updates contiguous.
    order = sorted(
        raw,
        key=lambda k: (
            int(raw[k][0] >= 15) + int(3 <= raw[k][0] < 12) + int(raw[k][0] >= 15)
            if raw[k][5]
            else 3,
            k,
        ),
    )
    mapping = {ix: j for j, ix in enumerate(order)}
    a = np.zeros((len(raw), 29))
    for k, r in raw.items():
        j = mapping[k]
        a[j, : len(r)] = r
        if r[1] != -1:
            a[j, 1] = mapping[r[1]]
    assert len(soma) == 24 and np.isfinite(a).all()
    topo = np.array([mapping[k] for k in sorted(raw)], "i")
    somas = np.array([mapping[soma[j]] for j in range(24)], "i")
    links = []
    with open("phase3/edges.csv") as f:
        for row in csv.DictReader(f):
            i = int(row["source"])
            j = int(row["target"])
            r = ["ampa", "nmda", "gabaa", "gabab"].index(row["receptor"])
            g = (
                1
                if row["src"] == "prox0"
                else 2
                if row["src"] == "L5_basket" and row["dst"] == "L5_pyramidal" and r == 2
                else 0
            )
            links.append(
                [
                    i,
                    mapping[targets[j, row["section"]]],
                    r,
                    float(row["realized_weight"]),
                    float(row["realized_delay"]),
                    g,
                ]
            )
    assert len(links) == 1521
    return {
        "nodes": a,
        "somas": somas,
        "order": topo,
        "edges": np.array(links),
        "counts": np.array(
            [
                sum(a[:, 5] > 0),
                sum((a[:, 5] > 0) & (a[:, 14] == 0)),
                sum((a[:, 5] > 0) & (a[:, 16] == 0)),
            ],
            "i",
        ),
    }


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "full"
    result = assemble(kind)
    print(
        kind,
        result["nodes"].shape,
        result["counts"],
        result["nodes"][result["somas"][-1]],
    )
    np.savez(base / (kind + ".npz"), **result)
